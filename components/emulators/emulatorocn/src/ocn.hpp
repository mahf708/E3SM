/**
 * @file ocn.hpp
 * @brief Ocean emulator component: a traced neural ocean presented to the
 *        coupler as a prognostic ocean.
 *
 * This class is *orchestration only*.  It knows nothing about Samudra and
 * nothing about neural networks: the checkpoint's layout is a ChannelTable
 * looked up by name, the model is an InferenceBackend built by the factory,
 * the forcing is a ForcingSource, the long-step cadence is an EmulatorClock,
 * the smoothing is a StateInterpolator and the surface handed to the coupler
 * is an OceanSurfaceExport.  Everything specific lives in one of those.
 *
 * ## The shape of a step
 *
 * The emulator advances on its own timestep -- five days for
 * SamudrACE-E3SMv3 -- and the coupler runs far faster.  So every coupler
 * step does:
 *
 *   1. accumulate the atmospheric forcing (both paths, always);
 *   2. tick the clock;
 *   3. if the interval closed *and* we have not already advanced at this
 *      model time: assemble the input tensor, run the model, roll the
 *      interpolation brackets, reset the accumulators;
 *   4. blend the brackets to where the coupler is inside the interval;
 *   5. export the surface state.
 *
 * Inference therefore happens on emulator boundaries only, and the coupler
 * always sees a continuous surface rather than a five-day step arriving as a
 * discontinuity.
 */

#ifndef EMULATOROCN_HPP
#define EMULATOROCN_HPP

#include <memory>
#include <string>
#include <vector>

#include "channel_table.hpp"
#include "emulator.hpp"
#include "emulator_c_api.hpp"
#include "emulator_clock.hpp"
#include "inference_backend.hpp"
#include "inference_config.hpp"
#include "mask_set.hpp"
#include "ocean_export.hpp"
#include "ocean_forcing.hpp"
#include "ocean_state_source.hpp"
#include "restart_state.hpp"
#include "side_channel.hpp"
#include "state_interpolator.hpp"

namespace emulator {

/**
 * @brief Settings read from the component's namelist.
 *
 * Parsed from the same line-oriented `key: value` file the inference layer
 * reads, so the ocean's settings and the backend's settings live together in
 * one `ocn_in` and there is one parser rather than two.
 */
struct OceanConfig {
  /// @brief Which checkpoint family's channel table to use.
  std::string emulator = "SamudrACE-E3SMv3";

  /// @brief 'coupler' or 'atm_raw'.  See ocean_forcing.hpp.
  std::string forcing_source = "atm_raw";

  /// @brief Multiplier on the coupler's precipitation channels.
  double precip_scale = 1.0;

  /// @brief Blend between the emulator brackets, or hold the newest flat.
  bool interpolate_state = true;

  /// @brief Initial-condition file; the component's state source reads it.
  std::string ic_file;

  /// @brief Chatty per-interval reporting.
  bool verbose = false;

  /// @brief Log the two-path forcing comparison every emulator interval.
  bool compare_forcing_paths = true;

  /**
   * @brief Read from a `key: value` file, ignoring anything unrecognised.
   *
   * `#` and `!` start a comment.  Keys are the field names above.  Unknown
   * keys are not an error: the same file carries the `inference.*` settings
   * the backend reads.
   */
  static OceanConfig from_file(const std::string &path);

  /// @brief Reject a nonsensical combination early, with a clear message.
  void validate() const;
};

/**
 * @brief Ocean emulator component.
 */
class EmulatorOcn : public Emulator {
public:
  EmulatorOcn();
  ~EmulatorOcn() override = default;

  // --- setup, before initialize() ----------------------------------------

  void create_instance(int comm, int comp_id, const std::string &input_file,
                       const std::string &log_file, int run_type,
                       int start_ymd, int start_tod);

  void set_grid_data(const EmulatorGridDesc &grid) override;

  void init_coupling_indices(
      const std::vector<std::string> &export_fields,
      const std::vector<std::string> &import_fields) override;

  void setup_coupling(const CouplingDesc &cpl) override;

  /**
   * @brief Supply the initial state and the masks.
   *
   * Injected rather than opened here, so the whole of the coupling logic is
   * testable with no I/O.  Must be called before initialize().
   */
  void set_state_source(std::shared_ptr<ocn::OceanStateSource> source);

  /**
   * @brief Use this backend instead of building one from the configuration.
   *
   * Injected for the same reason the state source is: it lets the whole of
   * the coupling logic -- accumulate, step, blend, export -- be driven by a
   * scripted model with a known answer, which is the only way to test that
   * the surface handed to the coupler actually follows the prediction.
   * Must be called before initialize().
   */
  void set_inference_backend(std::shared_ptr<inference::InferenceBackend> backend);

  // --- accessors ---------------------------------------------------------

  int get_num_local_cols() const override { return m_num_local_cols; }
  int get_num_global_cols() const override { return m_num_global_cols; }
  int get_nx() const override { return m_nx; }
  int get_ny() const override { return m_ny; }
  void get_local_col_gids(int *gids) const override;
  void get_cols_latlon(double *lat, double *lon) const override;
  void get_cols_area(double *area) const override;

  // --- for the MCT layer and for tests -----------------------------------

  /**
   * @brief Accumulate one coupler step of merged fluxes.
   *
   * Called from the import side of the MCT layer.  Arrays are npts doubles
   * in the coupler's own convention; the conversion into the emulator's is
   * the forcing source's job.
   */
  void accumulate_coupler_forcing(const double *taux, const double *tauy,
                                  const double *prec, const double *snow,
                                  const double *flus, const double *fsus,
                                  const double *flds, const double *fsds,
                                  const double *lhflx, const double *shflx);

  /**
   * @brief Accumulate one coupler step of the atmosphere emulator's own
   *        published channels.
   * @param channels ForcingChannel count * npts, channel-major
   */
  void accumulate_raw_forcing(const double *channels);

  /// @brief Set the model time, for the idempotence guard.
  void set_model_time(int ymd, int tod);

  /// @brief The surface state the coupler is to be handed.
  const ocn::OceanSurfaceFields &surface() const { return m_surface; }

  const ChannelTable &channels() const { return m_table; }
  const OceanConfig &config() const { return m_config; }
  const EmulatorClock &clock() const { return m_clock; }
  MaskSet &masks() { return m_masks; }

  /**
   * @brief Write everything that is live between coupler steps.
   *
   * Both interpolation brackets, both forcing accumulators with their
   * sample counts, and the clock including its advance guard.  Not the
   * masks or the static inputs: those come from the initial condition on
   * every run, and duplicating them is a way for the two to disagree.
   */
  void save_restart(RestartStore &store) const;

  /**
   * @brief Read it back.
   * @return the fields that were absent and defaulted, for the caller to log
   *
   * The raw-forcing accumulator is optional, because a restart written
   * before that path existed genuinely does not have it; everything else is
   * required.
   */
  RestartNotes load_restart(RestartStore &store);

  /// @brief Emulator advances performed since initialization.
  int inference_count() const { return m_inference_count; }

  /// @brief Which forcing source the last interval actually used.
  const std::string &active_forcing_source() const { return m_active_source; }

protected:
  void init_impl() override;
  void run_impl(int dt) override;
  void final_impl() override;
  void print_extra_info(std::ostream &os) const override;

private:
  /// @brief Read the static inputs, the masks and the initial state.
  void load_initial_state();

  /// @brief Fill the input tensor: statics, forcing, carried-forward state.
  void assemble_inputs();

  /// @brief Run the model and roll the interpolation brackets.
  void advance_emulator();

  /// @brief Choose the forcing source for the interval that just closed.
  ocn::ForcingSource &select_forcing_source();

  /**
   * @brief Take the atmosphere emulator's published flux channels, if any.
   *
   * Polled here rather than pushed by the coupling layer so that the MCT
   * shim does not have to know the side channel exists, and so a publication
   * is accumulated exactly once however many times run() is called.
   */
  void poll_side_channels();

  /// @brief Publish what an emulated atmosphere needs and cannot get from
  ///        the coupler: the sea-ice fraction and the unmerged sea surface.
  void publish_side_channels();

  /// @brief Log the two-path comparison, once per interval.
  void report_forcing_paths();

  std::size_t npts() const { return static_cast<std::size_t>(m_nx) * m_ny; }

  // --- grid --------------------------------------------------------------
  int m_nx = 0;
  int m_ny = 0;
  int m_num_local_cols = 0;
  int m_num_global_cols = 0;
  std::vector<int> m_col_gids;
  std::vector<double> m_lat;  ///< per column, degrees north
  std::vector<double> m_lon;  ///< per column, degrees east
  std::vector<double> m_area;
  std::vector<double> m_row_lat; ///< per latitude row, for the SSH slope

  // --- coupling ----------------------------------------------------------
  double *m_import_data = nullptr;
  double *m_export_data = nullptr;
  int m_num_imports = 0;
  int m_num_exports = 0;

  // --- configuration -----------------------------------------------------
  int m_comm = 0;
  std::string m_input_file;
  std::string m_log_file;
  int m_run_type = 0;
  OceanConfig m_config;
  inference::InferenceConfig m_inference_config;

  // --- the machinery -----------------------------------------------------
  ChannelTable m_table;
  EmulatorClock m_clock;
  StateInterpolator m_state;
  MaskSet m_masks;
  std::shared_ptr<ocn::OceanStateSource> m_state_source;
  std::shared_ptr<inference::InferenceBackend> m_backend;
  std::unique_ptr<ocn::OceanSurfaceExport> m_export;
  std::unique_ptr<ocn::CouplerForcingSource> m_coupler_forcing;
  std::unique_ptr<ocn::RawAtmForcingSource> m_raw_forcing;

  // --- buffers -----------------------------------------------------------
  std::vector<double> m_inputs;   ///< n_tensor_inputs * npts
  std::vector<double> m_outputs;  ///< n_outputs * npts
  std::vector<double> m_blended;  ///< n_outputs * npts
  std::vector<double> m_forcing;  ///< FORCING_COUNT * npts
  ocn::OceanSurfaceFields m_surface;

  // --- run state ---------------------------------------------------------
  int m_ymd = -1;
  int m_tod = -1;
  int m_inference_count = 0;
  std::string m_active_source = "none";
  bool m_warned_no_raw = false;

  /// Publication counter last consumed, so one publication is accumulated
  /// once even if the driver calls run() twice at the same model time.
  int m_last_raw_publication = 0;
  FieldSideChannel *m_atm_flux = nullptr; ///< in, may stay null
  FieldSideChannel *m_ocn_ice = nullptr;  ///< out
  std::vector<double> m_ice_publish;      ///< 2 * npts staging buffer
};

} // namespace emulator

#endif // EMULATOROCN_HPP
