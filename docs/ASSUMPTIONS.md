# What the simulator copies, and what it guesses

Every number in the simulator falls into one of four groups. The ML is only as
trustworthy as this table, so it is kept honest and short.

| Group | Meaning |
|---|---|
| **Device** | Copied from the Uncut Gem paper or firmware |
| **Real data** | Measured from the two real sweeps Quantum Village published (traced from their plots) |
| **Physics** | Textbook NV-centre physics, true for any diamond |
| **Guess** | Nobody has published this for the Uncut Gem yet. We train over a wide range so the model doesn't depend on one value |

## Device (copied)

| What | Value | Source |
|---|---|---|
| Frequency sweep | 2614 to 3122 MHz, 128 steps of 4 MHz | paper ("2.614GHz ... steps of 4MHz"), notebook (`2614+i*4` for 128 points) |
| Readings per point | mean of 6 ADC reads | firmware `get_avg_ADC` (`count = 6`) |
| ADC resolution | whole millivolts (`analogReadMilliVolts`), 12-bit ESP32 | firmware, paper |
| How users measure | average many sweeps with LED on, subtract an LED-off sweep | Quantum Village notebook (200 and 500 sweeps) |
| Microwave source | ADF4351 PLL, two GALI-84+ amplifiers | paper |
| Light | green LED (~532 nm), BPW34 photodiode, TL082 amplifier | paper |

## Real data (measured from their plots)

| What | Value we use | How we got it |
|---|---|---|
| LED-off level | ~1362 mV (train on 1330 to 1390) | real LED-off sweep |
| Interference shape | clusters of sharp dips, 10 to 15 mV deep | the 3 complete clusters in the real LED-off sweep are used directly as templates, blended and rescaled (0.5x to 1.6x) |
| Interference spacing | every 33 to 34 points (~134 MHz), first at point 14 | real LED-off sweep (train on 31 to 36, first at 10 to 18) |
| LED-on vs LED-off mismatch | subtraction leaves residue, small at low frequency and up to ~10 mV above 2930 MHz | real LED-on minus LED-off sweep (train on a mismatch ramp of -0.2..0.3 at the low end to -0.2..0.9 at the high end) |
| Stair pattern | ~3 mV square wave, period ~52 MHz, only with the LED on | real LED-on minus LED-off sweep (train on 0 to 4 mV, 44 to 64 MHz) |
| Fluorescence level | turning the LED on lowers the reading by ~165 mV | real LED-on minus LED-off sweep (train on 120 to 220 mV) |
| Signal polarity | the amplifier inverts, so less light means a HIGHER reading. A quantum dip shows up as an upward bump | same, and the upward bump at 2874 MHz |
| Noise of one sweep | ~4 mV | the 200-sweep average has ~0.29 mV of point-to-point noise, and 0.29 x sqrt(200) ~ 4 (train on 2.5 to 6 mV) |

Tracing a plot image is approximate (about ±0.2 mV per point), and it is only
two sweeps from one device on one day.

## Physics (textbook)

| What | Value |
|---|---|
| Zero-field splitting D | 2870 MHz, shifting -74 kHz per kelvin (train on ±10 K) |
| Gyromagnetic ratio | 28.0 MHz per mT |
| Crystal | 4 NV orientations along the diamond's <111> axes. We diagonalise the full spin-1 Hamiltonian for each, so off-axis fields are handled exactly (8 resonance lines) |
| Line shape | Lorentzian |

## Guesses (ranges)

| What | Training range | Why this range |
|---|---|---|
| Dip width (FWHM) | 4 to 20 MHz | typical for cheap high-NV-density diamonds with power broadening |
| Dip depth (contrast) | 0.3% to 4% (log-uniform) | the real candidate bump is ~6 mV out of 165 mV (~3.6%). Ensemble ODMR is usually 0.5 to 3% |
| Field strength | 0 to 11 mT, random direction | the paper estimates the test magnet at "0.005-0.01 T". Above ~9 mT the outermost lines can leave the sweep window, so the inner lines must carry the information |
| Strain splitting E | 0 to 5 MHz | cheap diamonds are strained |
| Orientation weights | 0.5 to 1.0 each | the microwave field reaches the 4 orientations differently |
| Microwave power ripple | 0 to 30% across the sweep | amplifier gain isn't flat |
| LED brightness drift | 0 to 0.15% during one sweep | the real data shows no visible drift, so kept small |
| Sweeps averaged | 5 to 500 (log-uniform) | the notebook uses 200 and 500 |
| Quirk drift between measurements of one unit | interference size ±5%, LED mismatch ±0.03 | unknown; this is what limits self-calibration, so it's kept non-zero on purpose |
| Units with no quantum signal (training) | 15% | teaches the "no signal" check (misaligned LED, bad diamond) |
| Calibration (setup) run | 100 to 300 sweeps, no magnet (Earth's field 0.025 to 0.065 mT) | about one to two minutes on the device |

## Not modelled (known gaps)

* Nitrogen hyperfine splitting (2.2 MHz), which is hidden inside the 4 MHz steps and the linewidth
* Loss of contrast when strong off-axis fields mix the spin states
* ESP32 ADC nonlinearity
* Mains (50/60 Hz) pickup and any time correlation between sweeps
* Anything that differs between individual Uncut Gem builds. We have data from one unit

The fix for all of these is the same: real raw sweeps from several devices,
which is the first step of the proposed fellowship work.
