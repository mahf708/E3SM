/**
 * @file mask_set.hpp
 * @brief Named 0/1 masks, and the rule that an emulator output is only a
 *        prediction where its own channel was masked in training.
 *
 * This type exists because of one defect, and it is worth writing the
 * defect down so the type is not later "simplified" away.
 *
 * A traced ocean emulator carries an ocean mask (44,892 cells of a
 * 180x360 grid).  Its sea-ice channels are masked far more tightly than
 * that in training -- 25,923 cells -- and outside that tighter footprint
 * the network was never shown ice, so what it emits there is a number and
 * not a prediction.  The reference implementation masks the channel on the
 * way in and never reads it on the way out, so the question never arises.
 * Exporting it on the ocean mask instead put sea-ice fractions above 0.5
 * into about 2,000 tropical and subtropical cells; the coupler treated
 * those as ice-covered, stopped exchanging heat with them, and they cooled
 * from 302 K to 272 K.  It accounted for essentially all of the sea surface
 * error against the reference, and the global mean hid it completely.
 *
 * The general statement is: **a mask is per channel, not per component**,
 * and an export has to be bounded by the mask belonging to the channel
 * being exported.  A MaskSet makes that a named thing a component looks up
 * rather than an assumption, and count() makes the footprints visible in a
 * log line -- which is how the discrepancy was eventually noticed.
 */

#ifndef E3SM_EMULATOR_MASK_SET_HPP
#define E3SM_EMULATOR_MASK_SET_HPP

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace emulator {

class MaskSet {
public:
  MaskSet() = default;

  /// @param npts Points in each mask (the local horizontal size).
  explicit MaskSet(std::size_t npts) : m_npts(npts) {}

  std::size_t npts() const { return m_npts; }

  /**
   * @brief Store a mask, copying it.
   * @throws std::runtime_error on a length mismatch
   */
  void set(const std::string &name, const double *values);

  /// @brief Store a mask from a vector.
  void set(const std::string &name, const std::vector<double> &values);

  bool has(const std::string &name) const;

  /**
   * @brief A stored mask.
   * @throws std::runtime_error if absent, naming the masks that are present
   */
  const std::vector<double> &get(const std::string &name) const;

  /**
   * @brief Copy one mask onto another name, for a documented fallback.
   *
   * Used when an initial condition predates a per-channel mask: falling back
   * to a wider mask is a defensible thing to do *once, loudly*, which is why
   * it is a named operation rather than a silent default.
   */
  void alias(const std::string &name, const std::string &existing);

  /// @brief Cells where the mask is greater than 0.5.
  std::size_t count(const std::string &name) const;

  /**
   * @brief Zero (or fill) a field outside a mask, in place.
   * @param name  Which mask bounds this field
   * @param field The field, npts() doubles, modified in place
   * @param fill  Value to write outside the mask
   */
  void apply(const std::string &name, double *field, double fill = 0.0) const;

  /// @brief Every stored mask name with its cell count, for a log line.
  std::string to_string() const;

  std::vector<std::string> names() const;

private:
  std::size_t m_npts = 0;
  std::map<std::string, std::vector<double>> m_masks;
};

} // namespace emulator

#endif // E3SM_EMULATOR_MASK_SET_HPP
