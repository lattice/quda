#include <quda.h>
#include <communicator_quda.h>
#include <lattice_field.h>
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

// Run on one GPU with QUDA_ENABLE_MPS=1 and P2P enabled.  This checks
// original-rank membership across communicator renumbering in both orderings.
struct Mapping {
  int dims[4];
  bool t_fast;
};

/**
   @brief Rank-from-coordinates map passed to initCommsGridQuda
   @param[in] coords Grid coordinates of the rank (4 dimensions)
   @param[in] data Pointer to the rank map describing the grid layout
   @return MPI rank at the given coordinates
*/
int rank_from_coords(const int *coords, void *data)
{
  auto &map = *static_cast<Mapping *>(data);
  int rank = 0;
  for (int i = 0; i < 4; i++) {
    int d = map.t_fast ? i : 3 - i;
    rank = rank * map.dims[d] + coords[d];
  }
  return rank;
}

/**
   @brief Verify that P2P is enabled or disabled for each neighbor
   according to QUDA_TEST_P2P_ISLANDS, across repeated switches between the
   full and a split communicator.  Also checks that each switch resets the
   halo buffer index and that the full communicator's config string is
   restored.
   @param[in] argc Argument count
   @param[in] argv Arguments
   @return 0 on success, nonzero on failure
*/
int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  int global_rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &global_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (!getenv("QUDA_TEST_P2P_ISLANDS")) MPI_Abort(MPI_COMM_WORLD, 2);
  Mapping map {{2, 1, 1, size / 2}, true};
  int split[4] = {1, 1, 1, 2};
  for (int i = 1; i < argc; i++) {
    std::string option(argv[i]);
    if (option == "--rank-order" && i + 1 < argc) {
      std::string order(argv[++i]);
      if (order != "col" && order != "row") MPI_Abort(MPI_COMM_WORLD, 2);
      map.t_fast = order == "col";
    } else if ((option == "--gridsize" || option == "--grid-partition") && i + 4 < argc) {
      int *values = option == "--gridsize" ? map.dims : split;
      for (int d = 0; d < 4; d++) values[d] = std::atoi(argv[++i]);
    } else {
      if (!global_rank) fprintf(stderr, "Usage: --rank-order col|row --gridsize X Y Z T --grid-partition X Y Z T\n");
      MPI_Abort(MPI_COMM_WORLD, 2);
    }
  }
  int volume = 1;
  for (int d = 0; d < 4; d++) {
    if (map.dims[d] < 1 || split[d] < 1 || map.dims[d] % split[d]) MPI_Abort(MPI_COMM_WORLD, 2);
    volume *= map.dims[d];
  }
  if (volume != size) MPI_Abort(MPI_COMM_WORLD, 2);
  initCommsGridQuda(4, map.dims, rank_from_coords, &map);
  initQuda(-1);
  std::vector<int> islands;
  std::stringstream input(getenv("QUDA_TEST_P2P_ISLANDS"));
  std::string token;
  while (std::getline(input, token, ',')) islands.push_back(std::stoi(token));
  int failures = 0;
  const char *p2p_env = getenv("QUDA_ENABLE_P2P");
  const bool p2p_enabled = !p2p_env || std::atoi(p2p_env) != 0;
  const std::string global_config = quda::comm_config_string();
  auto check = [&]() {
    std::string config = quda::comm_config_string();
    if (config.find(",p2p_islands=") == std::string::npos) failures++;
    if (config.find(quda::comm_peer2peer_force() ? ",p2p_force=1" : ",p2p_force=0") == std::string::npos)
      failures++;
    int length = config.size();
    quda::comm_broadcast(&length, sizeof(length));
    std::string reference(length, '\0');
    if (quda::comm_rank() == 0) reference = config;
    quda::comm_broadcast(reference.data(), reference.size());
    if (reference != config) failures++;
    if (quda::comm_rank() == 0) printf("Island tuning config: %s\n", config.c_str());
    std::vector<int> original_ranks(quda::comm_size());
    for (int rank = 0; rank < static_cast<int>(original_ranks.size()); rank++) {
      original_ranks[rank] = global_rank;
      quda::comm_broadcast(&original_ranks[rank], sizeof(int), rank);
    }
    for (int dim = 0; dim < 4; dim++) {
      for (int dir = 0; dir < 2; dir++) {
        int neighbor = quda::comm_neighbor_rank(dir, dim);
        bool expected = p2p_enabled && neighbor != quda::comm_rank()
          && islands[global_rank] == islands[original_ranks[neighbor]];
        if (quda::comm_peer2peer_enabled(dir, dim) != expected) failures++;
      }
    }
  };
  check();
  for (int repeat = 0; repeat < 3; repeat++) {
    // Simulate ranks finishing different amounts of independent work.
    // Even with no allocated ghost buffers, switching must align the phase.
    quda::LatticeField::bufferIndex = (global_rank + repeat) % 2;
    quda::push_communicator({split[0], split[1], split[2], split[3]});
    if (quda::LatticeField::bufferIndex != 0) failures++;
    check();
    quda::LatticeField::bufferIndex = (global_rank + repeat) % 2;
    quda::push_communicator(quda::default_comm_key);
    if (quda::LatticeField::bufferIndex != 0) failures++;
    if (global_config != quda::comm_config_string()) failures++;
    check();
  }
  MPI_Allreduce(MPI_IN_PLACE, &failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (!global_rank) printf("P2P island topology checks: %s (%d mismatches)\n", failures ? "FAIL" : "PASS", failures);
  endQuda();
  MPI_Finalize();
  return failures ? 1 : 0;
}
