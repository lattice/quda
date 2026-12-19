#include <gauge_field_order.h>
#include <copy_gauge_helper.hpp>
#include <instantiate.h>

namespace quda
{

  constexpr bool fine_grain() { return false; }

  template <typename FloatOut, typename FloatIn, int length, typename InOrder>
  void copyGauge(const InOrder &inOrder, GaugeField &out, const GaugeField &in, QudaFieldLocation location,
                 double scale, FloatOut *Out, FloatOut **outGhost, int type)
  {
    if (out.isNative()) {
      if (out.Reconstruct() == QUDA_RECONSTRUCT_NO) {
        if constexpr (std::is_same_v<FloatOut, float> && length == 18) {
          if (out.PerLinkScale()) {
            using G = per_link_gauge_t<FloatOut>;
            copyGauge<FloatOut, FloatIn, length, fine_grain()>(G(out, Out, outGhost), inOrder, out, in, location, scale,
                                                               type);
            return;
          }
        }
        typedef typename gauge_mapper<FloatOut, QUDA_RECONSTRUCT_NO>::type G;
        copyGauge<FloatOut, FloatIn, length, fine_grain()>(G(out, Out, outGhost), inOrder, out, in, location, scale,
                                                           type);
      } else if (out.Reconstruct() == QUDA_RECONSTRUCT_12) {
        if constexpr (is_enabled<QUDA_RECONSTRUCT_12>()) {
          typedef typename gauge_mapper<FloatOut, QUDA_RECONSTRUCT_12>::type G;
          copyGauge<FloatOut, FloatIn, length, fine_grain()>(G(out, Out, outGhost), inOrder, out, in, location, scale,
                                                             type);
        } else {
          errorQuda("QUDA_RECONSTRUCT=%d does not enable reconstruct-12", QUDA_RECONSTRUCT);
        }
      } else if (out.Reconstruct() == QUDA_RECONSTRUCT_8) {
        if constexpr (is_enabled<QUDA_RECONSTRUCT_8>()) {
          typedef typename gauge_mapper<FloatOut, QUDA_RECONSTRUCT_8>::type G;
          copyGauge<FloatOut, FloatIn, length, fine_grain()>(G(out, Out, outGhost), inOrder, out, in, location, scale,
                                                             type);
        } else {
          errorQuda("QUDA_RECONSTRUCT=%d does not enable reconstruct-8", QUDA_RECONSTRUCT);
        }
      } else if (out.Reconstruct() == QUDA_RECONSTRUCT_13) {
        if constexpr (is_enabled<QUDA_RECONSTRUCT_13>()) {
          typedef typename gauge_mapper<FloatOut, QUDA_RECONSTRUCT_13>::type G;
          copyGauge<FloatOut, FloatIn, length, fine_grain()>(G(out, Out, outGhost), inOrder, out, in, location, scale,
                                                             type);
        } else {
          errorQuda("QUDA_RECONSTRUCT=%d does not enable reconstruct-13", QUDA_RECONSTRUCT);
        }
      } else if (out.Reconstruct() == QUDA_RECONSTRUCT_9) {
        if constexpr (is_enabled<QUDA_RECONSTRUCT_9>()) {
          if (out.StaggeredPhase() == QUDA_STAGGERED_PHASE_MILC) {
            typedef typename gauge_mapper<FloatOut, QUDA_RECONSTRUCT_9, 18, QUDA_STAGGERED_PHASE_MILC>::type G;
            copyGauge<FloatOut, FloatIn, length, fine_grain()>(G(out, Out, outGhost), inOrder, out, in, location, scale,
                                                               type);
          } else if (out.StaggeredPhase() == QUDA_STAGGERED_PHASE_TIFR) {
            if constexpr (is_enabled<QUDA_TIFR_GAUGE_ORDER>()) {
              typedef typename gauge_mapper<FloatOut, QUDA_RECONSTRUCT_9, 18, QUDA_STAGGERED_PHASE_TIFR>::type G;
              copyGauge<FloatOut, FloatIn, length, fine_grain()>(G(out, Out, outGhost), inOrder, out, in, location,
                                                                 scale, type);
            } else {
              errorQuda("TIFR interface has not been built so TIFR phase type not enabled\n");
            }
          } else if (out.StaggeredPhase() == QUDA_STAGGERED_PHASE_NO) {
            typedef typename gauge_mapper<FloatOut, QUDA_RECONSTRUCT_9>::type G;
            copyGauge<FloatOut, FloatIn, length, fine_grain()>(G(out, Out, outGhost), inOrder, out, in, location, scale,
                                                               type);
          } else {
            errorQuda("Staggered phase type %d not supported", out.StaggeredPhase());
          }
        } else {
          errorQuda("QUDA_RECONSTRUCT=%d does not enable reconstruct-9", QUDA_RECONSTRUCT);
        }
      } else {
        errorQuda("Reconstruction %d and order %d not supported", out.Reconstruct(), out.Order());
      }
    } else if (out.Order() == QUDA_QDP_GAUGE_ORDER) {

      if constexpr (is_enabled<QUDA_QDP_GAUGE_ORDER>()) {
        copyGauge<FloatOut, FloatIn, length, fine_grain()>(QDPOrder<FloatOut, length>(out, Out, outGhost), inOrder, out,
                                                           in, location, scale, type);
      } else {
        errorQuda("QDP interface has not been built\n");
      }

    } else if (out.Order() == QUDA_QDPJIT_GAUGE_ORDER) {

      if constexpr (is_enabled<QUDA_QDPJIT_GAUGE_ORDER>()) {
        copyGauge<FloatOut, FloatIn, length, fine_grain()>(QDPJITOrder<FloatOut, length>(out, Out, outGhost), inOrder,
                                                           out, in, location, scale, type);
      } else {
        errorQuda("QDPJIT interface has not been built\n");
      }

    } else if (out.Order() == QUDA_CPS_WILSON_GAUGE_ORDER) {

      if constexpr (is_enabled<QUDA_CPS_WILSON_GAUGE_ORDER>()) {
        copyGauge<FloatOut, FloatIn, length, fine_grain()>(CPSOrder<FloatOut, length>(out, Out, outGhost), inOrder, out,
                                                           in, location, scale, type);
      } else {
        errorQuda("CPS interface has not been built\n");
      }

    } else if (out.Order() == QUDA_MILC_GAUGE_ORDER) {

      if constexpr (is_enabled<QUDA_MILC_GAUGE_ORDER>()) {
        copyGauge<FloatOut, FloatIn, length, fine_grain()>(MILCOrder<FloatOut, length>(out, Out, outGhost), inOrder,
                                                           out, in, location, scale, type);
      } else {
        errorQuda("MILC interface has not been built\n");
      }

    } else if (out.Order() == QUDA_MILC_SITE_GAUGE_ORDER) {

      if constexpr (is_enabled<QUDA_MILC_SITE_GAUGE_ORDER>()) {
        copyGauge<FloatOut, FloatIn, length, fine_grain()>(MILCSiteOrder<FloatOut, length>(out, Out, outGhost), inOrder,
                                                           out, in, location, scale, type);
      } else {
        errorQuda("MILC interface has not been built\n");
      }

    } else if (out.Order() == QUDA_BQCD_GAUGE_ORDER) {

      if constexpr (is_enabled<QUDA_BQCD_GAUGE_ORDER>()) {
        copyGauge<FloatOut, FloatIn, length, fine_grain()>(BQCDOrder<FloatOut, length>(out, Out, outGhost), inOrder,
                                                           out, in, location, scale, type);
      } else {
        errorQuda("BQCD interface has not been built\n");
      }

    } else if (out.Order() == QUDA_TIFR_GAUGE_ORDER) {

      if constexpr (is_enabled<QUDA_TIFR_GAUGE_ORDER>()) {
        copyGauge<FloatOut, FloatIn, length, fine_grain()>(TIFROrder<FloatOut, length>(out, Out, outGhost), inOrder,
                                                           out, in, location, scale, type);
      } else {
        errorQuda("TIFR interface has not been built\n");
      }

    } else if (out.Order() == QUDA_TIFR_PADDED_GAUGE_ORDER) {

      if constexpr (is_enabled<QUDA_TIFR_PADDED_GAUGE_ORDER>()) {
        copyGauge<FloatOut, FloatIn, length, fine_grain()>(TIFRPaddedOrder<FloatOut, length>(out, Out, outGhost),
                                                           inOrder, out, in, location, scale, type);
      } else {
        errorQuda("TIFR interface has not been built\n");
      }

    } else if (out.Order() == QUDA_OPENQCD_GAUGE_ORDER) {

      if constexpr (is_enabled<QUDA_OPENQCD_GAUGE_ORDER>()) {
        copyGauge<FloatOut, FloatIn, length, fine_grain()>(OpenQCDOrder<FloatOut, length>(out, Out, outGhost), inOrder,
                                                           out, in, location, scale, type);
      } else {
        errorQuda("OPENQCD interface has not been built\n");
      }

    } else {
      errorQuda("Gauge field %d order not supported", out.Order());
    }
  }

  template <typename FloatOut, typename FloatIn, int length>
  void copyGauge(GaugeField &out, const GaugeField &in, QudaFieldLocation location, double scale, FloatOut *Out,
                 FloatIn *In, FloatOut **outGhost, FloatIn **inGhost, int type)
  {

    // reconstruction only supported on FloatN fields currently
    if (in.isNative()) {
      if (in.Reconstruct() == QUDA_RECONSTRUCT_NO) {
        if constexpr (std::is_same_v<FloatIn, float> && length == 18) {
          if (in.PerLinkScale()) {
            using G = per_link_gauge_t<FloatIn>;
            copyGauge<FloatOut, FloatIn, length>(G(in, In, inGhost), out, in, location, scale, Out, outGhost, type);
            return;
          }
        }
        typedef typename gauge_mapper<FloatIn, QUDA_RECONSTRUCT_NO>::type G;
        copyGauge<FloatOut, FloatIn, length>(G(in, In, inGhost), out, in, location, scale, Out, outGhost, type);
      } else if (in.Reconstruct() == QUDA_RECONSTRUCT_12) {
        if constexpr (is_enabled<QUDA_RECONSTRUCT_12>()) {
          typedef typename gauge_mapper<FloatIn, QUDA_RECONSTRUCT_12>::type G;
          copyGauge<FloatOut, FloatIn, length>(G(in, In, inGhost), out, in, location, scale, Out, outGhost, type);
        } else {
          errorQuda("QUDA_RECONSTRUCT=%d does not enable reconstruct-12", QUDA_RECONSTRUCT);
        }
      } else if (in.Reconstruct() == QUDA_RECONSTRUCT_8) {
        if constexpr (is_enabled<QUDA_RECONSTRUCT_8>()) {
          typedef typename gauge_mapper<FloatIn, QUDA_RECONSTRUCT_8>::type G;
          copyGauge<FloatOut, FloatIn, length>(G(in, In, inGhost), out, in, location, scale, Out, outGhost, type);
        } else {
          errorQuda("QUDA_RECONSTRUCT=%d does not enable reconstruct-8", QUDA_RECONSTRUCT);
        }
      } else if (in.Reconstruct() == QUDA_RECONSTRUCT_13) {
        if constexpr (is_enabled<QUDA_RECONSTRUCT_13>()) {
          typedef typename gauge_mapper<FloatIn, QUDA_RECONSTRUCT_13>::type G;
          copyGauge<FloatOut, FloatIn, length>(G(in, In, inGhost), out, in, location, scale, Out, outGhost, type);
        } else {
          errorQuda("QUDA_RECONSTRUCT=%d does not enable reconstruct-13", QUDA_RECONSTRUCT);
        }
      } else if (in.Reconstruct() == QUDA_RECONSTRUCT_9) {
        if constexpr (is_enabled<QUDA_RECONSTRUCT_9>()) {
          if (in.StaggeredPhase() == QUDA_STAGGERED_PHASE_MILC) {
            typedef typename gauge_mapper<FloatIn, QUDA_RECONSTRUCT_9, 18, QUDA_STAGGERED_PHASE_MILC>::type G;
            copyGauge<FloatOut, FloatIn, length>(G(in, In, inGhost), out, in, location, scale, Out, outGhost, type);
          } else if (in.StaggeredPhase() == QUDA_STAGGERED_PHASE_NO) {
            typedef typename gauge_mapper<FloatIn, QUDA_RECONSTRUCT_9>::type G;
            copyGauge<FloatOut, FloatIn, length>(G(in, In, inGhost), out, in, location, scale, Out, outGhost, type);
          } else {
            errorQuda("Staggered phase type %d not supported", in.StaggeredPhase());
          }
        } else {
          errorQuda("QUDA_RECONSTRUCT=%d does not enable reconstruct-9", QUDA_RECONSTRUCT);
        }
      } else {
        errorQuda("Reconstruction %d and order %d not supported", in.Reconstruct(), in.Order());
      }
    } else if (in.Order() == QUDA_QDP_GAUGE_ORDER) {

      if constexpr (is_enabled<QUDA_QDP_GAUGE_ORDER>()) {
        copyGauge<FloatOut, FloatIn, length>(QDPOrder<FloatIn, length>(in, In, inGhost), out, in, location, scale, Out,
                                             outGhost, type);
      } else {
        errorQuda("QDP interface has not been built\n");
      }

    } else if (in.Order() == QUDA_QDPJIT_GAUGE_ORDER) {

      if constexpr (is_enabled<QUDA_QDPJIT_GAUGE_ORDER>()) {
        copyGauge<FloatOut, FloatIn, length>(QDPJITOrder<FloatIn, length>(in, In, inGhost), out, in, location, scale,
                                             Out, outGhost, type);
      } else {
        errorQuda("QDPJIT interface has not been built\n");
      }

    } else if (in.Order() == QUDA_CPS_WILSON_GAUGE_ORDER) {

      if constexpr (is_enabled<QUDA_CPS_WILSON_GAUGE_ORDER>()) {
        copyGauge<FloatOut, FloatIn, length>(CPSOrder<FloatIn, length>(in, In, inGhost), out, in, location, scale, Out,
                                             outGhost, type);
      } else {
        errorQuda("CPS interface has not been built\n");
      }

    } else if (in.Order() == QUDA_MILC_GAUGE_ORDER) {

      if constexpr (is_enabled<QUDA_MILC_GAUGE_ORDER>()) {
        copyGauge<FloatOut, FloatIn, length>(MILCOrder<FloatIn, length>(in, In, inGhost), out, in, location, scale, Out,
                                             outGhost, type);
      } else {
        errorQuda("MILC interface has not been built\n");
      }

    } else if (in.Order() == QUDA_MILC_SITE_GAUGE_ORDER) {

      if constexpr (is_enabled<QUDA_MILC_SITE_GAUGE_ORDER>()) {
        copyGauge<FloatOut, FloatIn, length>(MILCSiteOrder<FloatIn, length>(in, In, inGhost), out, in, location, scale,
                                             Out, outGhost, type);
      } else {
        errorQuda("MILC interface has not been built\n");
      }

    } else if (in.Order() == QUDA_BQCD_GAUGE_ORDER) {

      if constexpr (is_enabled<QUDA_BQCD_GAUGE_ORDER>()) {
        copyGauge<FloatOut, FloatIn, length>(BQCDOrder<FloatIn, length>(in, In, inGhost), out, in, location, scale, Out,
                                             outGhost, type);
      } else {
        errorQuda("BQCD interface has not been built\n");
      }

    } else if (in.Order() == QUDA_TIFR_GAUGE_ORDER) {

      if constexpr (is_enabled<QUDA_TIFR_GAUGE_ORDER>()) {
        copyGauge<FloatOut, FloatIn, length>(TIFROrder<FloatIn, length>(in, In, inGhost), out, in, location, scale, Out,
                                             outGhost, type);
      } else {
        errorQuda("TIFR interface has not been built\n");
      }

    } else if (in.Order() == QUDA_TIFR_PADDED_GAUGE_ORDER) {

      if constexpr (is_enabled<QUDA_TIFR_PADDED_GAUGE_ORDER>()) {
        copyGauge<FloatOut, FloatIn, length>(TIFRPaddedOrder<FloatIn, length>(in, In, inGhost), out, in, location,
                                             scale, Out, outGhost, type);
      } else {
        errorQuda("TIFR interface has not been built\n");
      }

    } else if (in.Order() == QUDA_OPENQCD_GAUGE_ORDER) {

      if constexpr (is_enabled<QUDA_OPENQCD_GAUGE_ORDER>()) {
        copyGauge<FloatOut, FloatIn, length>(OpenQCDOrder<FloatIn, length>(in, In, inGhost), out, in, location, scale,
                                             Out, outGhost, type);
      } else {
        errorQuda("OPENQCD interface has not been built\n");
      }

    } else {
      errorQuda("Gauge field order %d not supported", in.Order());
    }
  }

  void checkMomOrder(const GaugeField &u);

  template <typename Arg> void copyMom(Arg &arg, GaugeField &out, const GaugeField &in, QudaFieldLocation location)
  {
    arg.max = out.CopyMeasure();
    CopyGauge<Arg> momCopier(arg, out, in, location);
    momCopier.apply(device::get_default_stream());
  }

  template <typename FloatOut, typename FloatIn> struct GaugeCopy {
    GaugeCopy(GaugeField &out, const GaugeField &in, QudaFieldLocation location, double scale, void *Out_, void *In_,
              void **outGhost_, void **inGhost_, int type)
    {
      FloatOut *Out = reinterpret_cast<FloatOut *>(Out_);
      FloatIn *In = reinterpret_cast<FloatIn *>(In_);
      FloatOut **outGhost = reinterpret_cast<FloatOut **>(outGhost_);
      FloatIn **inGhost = reinterpret_cast<FloatIn **>(inGhost_);

      if (in.Ncolor() != 3 && out.Ncolor() != 3) {
        errorQuda("Unsupported number of colors; out.Nc=%d, in.Nc=%d", out.Ncolor(), in.Ncolor());
      }

      if (out.Geometry() != in.Geometry()) {
        errorQuda("Field geometries %d %d do not match", out.Geometry(), in.Geometry());
      }

      if (in.LinkType() != QUDA_ASQTAD_MOM_LINKS && out.LinkType() != QUDA_ASQTAD_MOM_LINKS) {
        // we are doing gauge field packing
        copyGauge<FloatOut, FloatIn, 18>(out, in, location, scale, Out, In, outGhost, inGhost, type);
      } else {
        checkMomOrder(in);
        checkMomOrder(out);

        // momentum only currently supported on MILC (10), TIFR (18) and Float2 (10) fields currently
        if (out.Order() == QUDA_NATIVE_GAUGE_ORDER) {
          if (in.Order() == QUDA_NATIVE_GAUGE_ORDER) {
            if (in.Reconstruct() == QUDA_RECONSTRUCT_10 and out.Reconstruct() == QUDA_RECONSTRUCT_10) {
              using momIn = typename gauge_mapper<FloatIn, QUDA_RECONSTRUCT_10, 10>::type;
              using momOut = typename gauge_mapper<FloatOut, QUDA_RECONSTRUCT_10, 10>::type;
              CopyGaugeArg<FloatOut, FloatIn, 10, fine_grain(), momOut, momIn> arg(momOut(out, Out, 0),
                                                                                   momIn(in, In, 0), in, scale);
              copyMom<decltype(arg)>(arg, out, in, location);
            } else if (in.Reconstruct() == QUDA_RECONSTRUCT_10) {
              using momIn = typename gauge_mapper<FloatIn, QUDA_RECONSTRUCT_10>::type;
              using momOut = typename gauge_mapper<FloatOut, QUDA_RECONSTRUCT_NO>::type;
              CopyGaugeArg<FloatOut, FloatIn, 18, fine_grain(), momOut, momIn> arg(momOut(out, Out, 0),
                                                                                   momIn(in, In, 0), in, scale);
              copyMom<decltype(arg)>(arg, out, in, location);
            } else {
              using momIn = typename gauge_mapper<FloatIn, QUDA_RECONSTRUCT_NO>::type;
              using momOut = typename gauge_mapper<FloatOut, QUDA_RECONSTRUCT_10>::type;
              CopyGaugeArg<FloatOut, FloatIn, 18, fine_grain(), momOut, momIn> arg(momOut(out, Out, 0),
                                                                                   momIn(in, In, 0), in, scale);
              copyMom<decltype(arg)>(arg, out, in, location);
            }
          } else if (in.Order() == QUDA_QDP_GAUGE_ORDER) {
            if constexpr (is_enabled<QUDA_QDP_GAUGE_ORDER>()) {
              using momOut = typename gauge_mapper<FloatOut, QUDA_RECONSTRUCT_10, 10>::type;
              typedef QDPOrder<FloatIn, 10> momIn;
              CopyGaugeArg<FloatOut, FloatIn, 10, fine_grain(), momOut, momIn> arg(momOut(out, Out, 0), momIn(in, In),
                                                                                   in, scale);
              copyMom<decltype(arg)>(arg, out, in, location);
            } else {
              errorQuda("QDP interface has not been built\n");
            }
          } else if (in.Order() == QUDA_MILC_GAUGE_ORDER) {
            if constexpr (is_enabled<QUDA_MILC_GAUGE_ORDER>()) {
              using momOut = typename gauge_mapper<FloatOut, QUDA_RECONSTRUCT_10, 10>::type;
              typedef MILCOrder<FloatIn, 10> momIn;
              CopyGaugeArg<FloatOut, FloatIn, 10, fine_grain(), momOut, momIn> arg(momOut(out, Out, 0), momIn(in, In),
                                                                                   in, scale);
              copyMom<decltype(arg)>(arg, out, in, location);
            } else {
              errorQuda("MILC interface has not been built\n");
            }
          } else if (in.Order() == QUDA_MILC_SITE_GAUGE_ORDER) {
            if constexpr (is_enabled<QUDA_MILC_SITE_GAUGE_ORDER>()) {
              using momOut = typename gauge_mapper<FloatOut, QUDA_RECONSTRUCT_10, 10>::type;
              typedef MILCSiteOrder<FloatIn, 10> momIn;
              CopyGaugeArg<FloatOut, FloatIn, 10, fine_grain(), momOut, momIn> arg(momOut(out, Out, 0), momIn(in, In),
                                                                                   in, scale);
              copyMom<decltype(arg)>(arg, out, in, location);
            } else {
              errorQuda("MILC interface has not been built\n");
            }
          } else if (in.Order() == QUDA_TIFR_GAUGE_ORDER) {
            if constexpr (is_enabled<QUDA_TIFR_GAUGE_ORDER>()) {
              using momOut = typename gauge_mapper<FloatOut, QUDA_RECONSTRUCT_10>::type;
              typedef TIFROrder<FloatIn, 18> momIn;
              CopyGaugeArg<FloatOut, FloatIn, 18, fine_grain(), momOut, momIn> arg(momOut(out, Out, 0), momIn(in, In),
                                                                                   in, scale);
              copyMom<decltype(arg)>(arg, out, in, location);
            } else {
              errorQuda("TIFR interface has not been built\n");
            }
          } else if (in.Order() == QUDA_TIFR_PADDED_GAUGE_ORDER) {
            if constexpr (is_enabled<QUDA_TIFR_PADDED_GAUGE_ORDER>()) {
              using momOut = typename gauge_mapper<FloatOut, QUDA_RECONSTRUCT_10>::type;
              typedef TIFRPaddedOrder<FloatIn, 18> momIn;
              CopyGaugeArg<FloatOut, FloatIn, 18, fine_grain(), momOut, momIn> arg(momOut(out, Out, 0), momIn(in, In),
                                                                                   in, scale);
              copyMom<decltype(arg)>(arg, out, in, location);
            } else {
              errorQuda("TIFR interface has not been built\n");
            }
          } else {
            errorQuda("Gauge field orders %d not supported", in.Order());
          }
        } else if (out.Order() == QUDA_QDP_GAUGE_ORDER) {
          if constexpr (is_enabled<QUDA_QDP_GAUGE_ORDER>()) {
            typedef QDPOrder<FloatOut, 10> momOut;
            if (in.Order() == QUDA_NATIVE_GAUGE_ORDER) {
              using momIn = typename gauge_mapper<FloatIn, QUDA_RECONSTRUCT_10, 10>::type;
              CopyGaugeArg<FloatOut, FloatIn, 10, fine_grain(), momOut, momIn> arg(momOut(out, Out), momIn(in, In, 0),
                                                                                   in, scale);
              copyMom<decltype(arg)>(arg, out, in, location);
            } else if (in.Order() == QUDA_MILC_GAUGE_ORDER) {
              if constexpr (is_enabled<QUDA_MILC_GAUGE_ORDER>()) {
                typedef MILCOrder<FloatIn, 10> momIn;
                CopyGaugeArg<FloatOut, FloatIn, 10, fine_grain(), momOut, momIn> arg(momOut(out, Out), momIn(in, In),
                                                                                     in, scale);
                copyMom<decltype(arg)>(arg, out, in, location);
              } else {
                errorQuda("MILC interface has not been built\n");
              }
            } else {
              errorQuda("Gauge field orders %d not supported", in.Order());
            }
          } else {
            errorQuda("QDP interface has not been built\n");
          }
        } else if (out.Order() == QUDA_MILC_GAUGE_ORDER) {
          if constexpr (is_enabled<QUDA_MILC_GAUGE_ORDER>()) {
            typedef MILCOrder<FloatOut, 10> momOut;
            if (in.Order() == QUDA_NATIVE_GAUGE_ORDER) {
              using momIn = typename gauge_mapper<FloatIn, QUDA_RECONSTRUCT_10, 10>::type;
              CopyGaugeArg<FloatOut, FloatIn, 10, fine_grain(), momOut, momIn> arg(momOut(out, Out), momIn(in, In, 0),
                                                                                   in, scale);
              copyMom<decltype(arg)>(arg, out, in, location);
            } else if (in.Order() == QUDA_MILC_GAUGE_ORDER) {
              typedef MILCOrder<FloatIn, 10> momIn;
              CopyGaugeArg<FloatOut, FloatIn, 10, fine_grain(), momOut, momIn> arg(momOut(out, Out), momIn(in, In), in,
                                                                                   scale);
              copyMom<decltype(arg)>(arg, out, in, location);
            } else if (in.Order() == QUDA_QDP_GAUGE_ORDER) {
              if constexpr (is_enabled<QUDA_QDP_GAUGE_ORDER>()) {
                typedef QDPOrder<FloatIn, 10> momIn;
                CopyGaugeArg<FloatOut, FloatIn, 10, fine_grain(), momOut, momIn> arg(momOut(out, Out), momIn(in, In),
                                                                                     in, scale);
                copyMom<decltype(arg)>(arg, out, in, location);
              } else {
                errorQuda("QDP interface has not been built\n");
              }
            } else {
              errorQuda("Gauge field orders %d not supported", in.Order());
            }
          } else {
            errorQuda("MILC interface has not been built\n");
          }
        } else if (out.Order() == QUDA_MILC_SITE_GAUGE_ORDER) {
          if constexpr (is_enabled<QUDA_MILC_SITE_GAUGE_ORDER>()) {
            typedef MILCSiteOrder<FloatOut, 10> momOut;
            if (in.Order() == QUDA_NATIVE_GAUGE_ORDER) {
              using momIn = typename gauge_mapper<FloatIn, QUDA_RECONSTRUCT_10, 10>::type;
              CopyGaugeArg<FloatOut, FloatIn, 10, fine_grain(), momOut, momIn> arg(momOut(out, Out), momIn(in, In, 0),
                                                                                   in, scale);
              copyMom<decltype(arg)>(arg, out, in, location);
            } else if (in.Order() == QUDA_MILC_SITE_GAUGE_ORDER) {
              typedef MILCSiteOrder<FloatIn, 10> momIn;
              CopyGaugeArg<FloatOut, FloatIn, 10, fine_grain(), momOut, momIn> arg(momOut(out, Out), momIn(in, In), in,
                                                                                   scale);
              copyMom<decltype(arg)>(arg, out, in, location);
            } else {
              errorQuda("Gauge field orders %d not supported", in.Order());
            }
          } else {
            errorQuda("MILC interface has not been built\n");
          }
        } else if (out.Order() == QUDA_TIFR_GAUGE_ORDER) {
          if constexpr (is_enabled<QUDA_TIFR_GAUGE_ORDER>()) {
            typedef TIFROrder<FloatOut, 18> momOut;
            if (in.Order() == QUDA_NATIVE_GAUGE_ORDER) {
              using momIn = typename gauge_mapper<FloatIn, QUDA_RECONSTRUCT_10>::type;
              CopyGaugeArg<FloatOut, FloatIn, 18, fine_grain(), momOut, momIn> arg(momOut(out, Out), momIn(in, In, 0),
                                                                                   in, scale);
              copyMom<decltype(arg)>(arg, out, in, location);
            } else if (in.Order() == QUDA_TIFR_GAUGE_ORDER) {
              typedef TIFROrder<FloatIn, 18> momIn;
              CopyGaugeArg<FloatOut, FloatIn, 18, fine_grain(), momOut, momIn> arg(momOut(out, Out), momIn(in, In), in,
                                                                                   scale);
              copyMom<decltype(arg)>(arg, out, in, location);
            } else {
              errorQuda("Gauge field orders %d not supported", in.Order());
            }
          } else {
            errorQuda("TIFR interface has not been built\n");
          }
        } else if (out.Order() == QUDA_TIFR_PADDED_GAUGE_ORDER) {
          if constexpr (is_enabled<QUDA_TIFR_PADDED_GAUGE_ORDER>()) {
            typedef TIFRPaddedOrder<FloatOut, 18> momOut;
            if (in.Order() == QUDA_NATIVE_GAUGE_ORDER) {
              using momIn = typename gauge_mapper<FloatIn, QUDA_RECONSTRUCT_10>::type;
              CopyGaugeArg<FloatOut, FloatIn, 18, fine_grain(), momOut, momIn> arg(momOut(out, Out), momIn(in, In, 0),
                                                                                   in, scale);
              copyMom<decltype(arg)>(arg, out, in, location);
            } else if (in.Order() == QUDA_TIFR_PADDED_GAUGE_ORDER) {
              typedef TIFRPaddedOrder<FloatIn, 18> momIn;
              CopyGaugeArg<FloatOut, FloatIn, 18, fine_grain(), momOut, momIn> arg(momOut(out, Out), momIn(in, In), in,
                                                                                   scale);
              copyMom<decltype(arg)>(arg, out, in, location);
            } else {
              errorQuda("Gauge field orders %d not supported", in.Order());
            }
          } else {
            errorQuda("TIFR interface has not been built\n");
          }
        } else {
          errorQuda("Gauge field orders %d not supported", out.Order());
        }
      }
    }
  };

} // namespace quda
