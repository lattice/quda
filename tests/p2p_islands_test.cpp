#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>
#include <communicator_quda.h>
#include <lattice_field.h>
#include <test.h>

/*
   This test checks the P2P island emulation controlled by the
   QUDA_TEST_P2P_ISLANDS environment variable: a comma-separated list
   with one island ID per rank of the original (full) communicator.
   Ranks in different islands must never use peer-to-peer communication
   with each other, even if they share a node/GPU.

   For the full communicator, and then repeatedly for every valid split of it
   (or just the one selected with --grid-partition), we check that
   - the tuning config string identifies the islands and is identical on all ranks,
   - peer-to-peer is enabled with a neighbor if and only if it is allowed
     by QUDA_ENABLE_P2P (as set in the environment) and the neighbor is in the same island, and
   - switching communicators realigns the halo double-buffer index and
     restores the full communicator's config string.

   Run on at least two ranks, e.g. on a single GPU with QUDA_ENABLE_MPS=1:
     QUDA_TEST_P2P_ISLANDS=0,0,1,1 mpirun -np 4 p2p_islands_test --gridsize 1 1 1 4
   The test is skipped if QUDA_TEST_P2P_ISLANDS is unset or there is only one rank.
*/

using namespace quda;

/**
   @brief All nontrivial splits of the current (full) communicator, i.e.,
   split factors that divide the grid extent in every dimension
   @return List of split keys, excluding the trivial 1 1 1 1 split
*/
std::vector<CommKey> all_splits()
{
  auto divisors = [](int n) {
    std::vector<int> d;
    for (int i = 1; i <= n; i++)
      if (n % i == 0) d.push_back(i);
    return d;
  };

  std::vector<CommKey> splits;
  for (int x : divisors(comm_dim(0)))
    for (int y : divisors(comm_dim(1)))
      for (int z : divisors(comm_dim(2)))
        for (int t : divisors(comm_dim(3))) {
          CommKey split(x, y, z, t);
          if (!(split == default_comm_key)) splits.push_back(split);
        }
  return splits;
}

struct P2PIslandsTest : public ::testing::Test {

  /** Island ID of each rank of the original (full) communicator */
  std::vector<int> islands;

  /** Rank in the original (full) communicator */
  int original_rank = -1;

  /** Whether QUDA_ENABLE_P2P (taken from the environment, as for all tests) permits any peer-to-peer */
  bool p2p_enabled = true;

  /** Config string of the full communicator, used to verify it is restored */
  std::string full_config;

  /**
     @brief Parse QUDA_TEST_P2P_ISLANDS and record the state of the
     full communicator.  Skips the test if islands cannot be tested.
  */
  void SetUp() override
  {
    const char *env = getenv("QUDA_TEST_P2P_ISLANDS");
    if (!env) GTEST_SKIP() << "QUDA_TEST_P2P_ISLANDS is not set";
    if (comm_size() < 2) GTEST_SKIP() << "Requires at least two ranks";

    std::stringstream input(env);
    std::string token;
    while (std::getline(input, token, ',')) islands.push_back(std::stoi(token));
    ASSERT_EQ(islands.size(), comm_size()) << "QUDA_TEST_P2P_ISLANDS needs one ID per rank";

    original_rank = comm_rank();
    const char *p2p_env = getenv("QUDA_ENABLE_P2P");
    p2p_enabled = !p2p_env || std::atoi(p2p_env) != 0;
    full_config = comm_config_string();
  }

  /**
     @brief Check the tuning config string of the current communicator
     @return Number of mismatches found on this rank
  */
  int check_config() const
  {
    int failures = 0;
    std::string config = comm_config_string();

    // The config string must identify the islands.
    if (config.find(",p2p_islands=") == std::string::npos) failures++;

    // All ranks must agree, otherwise they could select different tuned policies.
    int length = config.size();
    comm_broadcast(&length, sizeof(length));
    std::string reference(length, '\0');
    if (comm_rank() == 0) reference = config;
    comm_broadcast(reference.data(), reference.size());
    if (reference != config) failures++;

    printfQuda("Island tuning config: %s\n", config.c_str());
    return failures;
  }

  /**
     @brief Check which neighbors of the current communicator have
     peer-to-peer enabled: only those in the same island as this rank
     @return Number of mismatches found on this rank
  */
  int check_neighbors() const
  {
    int failures = 0;

    // Original (full communicator) rank of every rank in the current communicator,
    // since islands are defined in terms of the original ranks.
    std::vector<int> original_ranks(comm_size());
    for (int rank = 0; rank < static_cast<int>(original_ranks.size()); rank++) {
      original_ranks[rank] = original_rank;
      comm_broadcast(&original_ranks[rank], sizeof(int), rank);
    }

    for (int dim = 0; dim < 4; dim++) {
      for (int dir = 0; dir < 2; dir++) {
        int neighbor = comm_neighbor_rank(dir, dim);
        bool expected = p2p_enabled && neighbor != comm_rank()
          && islands[original_rank] == islands[original_ranks[neighbor]];
        if (comm_peer2peer_enabled(dir, dim) != expected) failures++;
      }
    }
    return failures;
  }

  /**
     @brief Check the config string and the P2P neighbors of the current communicator
     @return Number of mismatches found on this rank
  */
  int check_communicator() const { return check_config() + check_neighbors(); }
};

TEST_F(P2PIslandsTest, topology)
{
  int failures = check_communicator();

  // Check the split requested on the command line, or every valid split of the grid.
  // (A no-op switch would not realign the buffer index, so the trivial split is never used.)
  const CommKey requested(grid_partition[0], grid_partition[1], grid_partition[2], grid_partition[3]);
  const auto splits = requested == default_comm_key ? all_splits() : std::vector<CommKey> {requested};

  for (const auto &split : splits) {
    printfQuda("Checking split [%d,%d,%d,%d]\n", split[0], split[1], split[2], split[3]);
    for (int repeat = 0; repeat < 3; repeat++) {
      // Simulate ranks finishing different amounts of independent work.
      // Even with no allocated ghost buffers, switching must align the phase.
      LatticeField::bufferIndex = (original_rank + repeat) % 2;
      push_communicator(split);
      if (LatticeField::bufferIndex != 0) failures++;
      failures += check_communicator();

      LatticeField::bufferIndex = (original_rank + repeat) % 2;
      push_communicator(default_comm_key);
      if (LatticeField::bufferIndex != 0) failures++;
      if (full_config != comm_config_string()) failures++;
      failures += check_communicator();
    }
  }

  // Back on the full communicator: combine the results of all ranks so they agree on pass/fail.
  comm_allreduce_int(failures);
  EXPECT_EQ(failures, 0) << "P2P island topology mismatches";
}

int main(int argc, char **argv)
{
  quda_test test("p2p_islands_test", argc, argv);
  test.init();
  return test.execute();
}
