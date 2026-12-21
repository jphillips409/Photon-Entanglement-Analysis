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
- CFDSim.py: contains the code to fit the wave forms and perform a basic CFD analysis. This would need to be modified to perform a new CFD analysis across all the wave forms in a file.

# Experiment and Data Format
Coordinate system:
- y is vertical
- z is the annihilation and scattering detector axis
- x north/south.

The entanglement experiment is composed of three sections:
  - A central lead brick house in which a 511-keV photon source sits (Na-22) with two holes through which back-to-back annihilation photons can escape. The holes are aligned on the z-axis.
  - A East detector side (perpendicular to the East hole in the lead). A scattering detector (currently some form of BC plastic) faces the hole and is centered along its axis. A single NaI(Tl) "analyzer" detector is in the plane perpendicular to the scattering detector and aligned to detector Compton-scattered photons at 90 degrees. The phi angle of this detector is 0 degrees (aligned on the x-axis), which is the north position.
  - A West detector side that is just like the East except there are 5 NaI(Tl) analyzer detectors spaced by 45 degrees.
