Readme - C++ / OpenCV

This project processes a labelled PGM slice, adds/rebuilds VAT and SAT region, applies a VAT-driven outward pressure warp, colourises the result, saves before/after PNGs, and displays comparison windows.


Folder Layout
Place the compiled executable next to the pgmmod folder:
project/
├── vat_push
├── pgmmod/
│   ├── v1_0600.pgm
│   ├── v1_0601.pgm
│   └── ...
└── results/
The results folder is created automatically if it does not already exist.

Build
Linux / macOS
g++ main.cpp -std=c++17 `pkg-config --cflags --libs opencv4` -o vat_push
Alternative Linux command
g++ main.cpp -std=c++17 -o vat_push $(pkg-config --cflags --libs opencv4)
Windows notes
Use Visual Studio or CMake with OpenCV configured in your environment. Make sure the OpenCV include and library paths are available to the compiler/linker.

Run
Process the default slice, layer 600:
./vat_push
Process a specific layer:
./vat_push 650
The program expects the input file:
pgmmod/v1_0650.pgm
for layer 650.

Output
For layer 600, the program saves:
results/layer_0600_before.png
results/layer_0600_after.png
It also opens two display windows:
•	BEFORE layer 600
•	AFTER layer 600
Press any key while a display window is active to close the windows and finish the program.

Label Values
The program uses the following label values:
Tissue / Region	Value
Air	0
Bone	45
Fat	48
Muscle	49
Skin	51
VAT	148
SAT	149
Any label not listed above is treated as Organs/Other.
Colour Legend
The output PNGs use BGR colours internally through OpenCV:
Tissue / Region	Colour
Air	Black
Bone	Light blue
Muscle	Dark red
Skin	Red/orange
VAT	Orange
SAT	Yellow
Legacy fat	Cyan/orange tone
Organs/Other	Purple

Main Pipeline
The transformation follows this order:
1.	Fill enclosed internal air as VAT.
2.	Build realistic VAT regions.
3.	Apply VAT-driven outward pressure warp.
4.	Expand SAT outward from the body contour.
5.	Fill remaining internal air as VAT.
6.	Smooth the outer contour.
7.	Rebuild skin as an outer-only contour.
8.	Save and display before/after results.

Important Parameters
Inside processOneSlice, the main call is:
cv::Mat after = transformSliceVatPush(
    before,
    1.00,   // vatLevel
    100.0,  // pushStrength
    22.0,   // blurSigma
    0.025,  // decay
    21      // satK
);
Useful parameters to tune:
Parameter	Effect
vatLevel	Amount of fillable internal space converted to VAT. Range: 0.0 to 1.0.
pushStrength	Strength of outward tissue displacement. Higher values create stronger expansion.
blurSigma	Smoothness/spread of VAT pressure field.
decay	How quickly pressure fades with distance from VAT.
satK	Size of outward SAT expansion kernel.

Troubleshooting
Could not find pgmmod/v1_0600.pgm
Make sure:
•	The pgmmod folder is beside the executable.
•	The slice filename uses four digits, for example v1_0600.pgm.
•	You are running the executable from the correct location.
OpenCV not found during compilation
Install OpenCV development files and confirm pkg-config can find OpenCV:
pkg-config --cflags --libs opencv4
If that fails, install OpenCV or configure your include/library paths manually.
Display windows do not appear
This can happen on headless servers or remote terminals without GUI forwarding. The PNG files are still saved in results/.
Image looks too distorted
Lower pushStrength, for example:
pushStrength = 40.0;
VAT/SAT regions look too thick
Try reducing:
satK
skinExclusionPx
organRingK
organRingIters

Notes
•	The program reads both binary P5 and ASCII P2 PGM files.
•	16-bit PGM files are converted to 8-bit internally.
•	The code assumes label images, not ordinary grayscale medical images.
•	Because OpenCV uses BGR ordering, colour constants are written as BGR values, not RGB.

