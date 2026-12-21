# Photon-Entanglement-Analysis
Python codes used to analyze the data from the photon-entanglement experiment set up in the Radiochemistry teaching lab.

# Necessary Packages
 - sys
 - pathlib
 - numpy
 - scipy
 - matplotlib
 - math

# File Description
- runfile.txt: set the data path, figure output path, whether or not to unpack wave forms (only for files with waves on, see RunLog.xlsx in Box), whether or not to unpack all the data in the file, whether or not to include a CFD correction (WIP), and the CFD correction spline file (WIP).
- CFDTest.py: looks at the relative time stamp between the two scattering detectors to see its dependence on the clock cycle.
- CFDSim.py: contains the code to fit the wave forms (exponentially modified Gaussian) and perform a basic CFD analysis. This would need to be modified to perform a new CFD analysis across all the wave forms in a file.

# Channel Mapping
0. West plastic scatterer
1. East plastic scatterer
2. West NaI(Tl) analyzer (0 deg, north)
3. East NaI(Tl) analyzer (0 deg, north)
4. East NaI(Tl) analyzer (45 deg)
5. East NaI(Tl) analyzer (90 deg, vertical)
6. East NaI(Tl) analyzer (135 deg)
7. East NaI(Tl) analyzer (180 deg, south)

# Experiment and Data Format
Coordinate system:
- y is vertical
- z is the annihilation and scattering detector axis
- x north/south.

The entanglement experiment is composed of three sections:
  - A central lead brick house in which a 511-keV photon source sits (Na-22) with two holes through which back-to-back annihilation photons can escape. The holes are aligned on the z-axis.
  - A West detector side (perpendicular to the West hole in the lead). A scattering detector (currently some form of BC plastic) faces the hole and is centered along its axis. A single NaI(Tl) "analyzer" detector is in the plane perpendicular to the scattering detector and aligned to detector Compton-scattered photons at 90 degrees. The phi angle of this detector is 0 degrees (aligned on the x-axis), which is the north position.
  - A East detector side that is just like the West except there are 5 NaI(Tl) analyzer detectors spaced by 45 degrees.

The data is read out into a csv file. Each "event" is a single hit on a channel. There are two types of events with the following columns in sequence:
 - Without wave forms:
   - Board # (always 0)
   - Channel number (0-7)
   - Time stamp in ps (relative to start of run)
   - Energy (Q from long integration gate)
   - Energy short (Q from short integration gate, not used here)
   - Flags in hex format. Usually not needed but can be helpful if you want to look at the saturated event rate.
 - With wave forms:
   - Same format but with 2 additions immediately following Flags:
     - Probe_code (idk what this does).
     - Wave form samples starting from time zero. Number of samples for this digitizer is (digitization length / 2) as it is a 2 ns digitizer. So, to convert from samples to time, multiply the sample indices by 2.

You should be looking at East-West coincidences unless running is Singles All mode (see Box folder README), and both codes perform East-West matching for the plastic scatterers. 
