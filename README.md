# uno_crawshaw_data_transformation
## Data credits
Source images: "Uno Cards" dataset by Adam Crawshaw, via Roboflow
(https://public.roboflow.com/object-detection/uno-cards), modified MIT licence
(https://firstdonoharm.dev/).

Symbol-model training images: "UNO Card Recognition Software" dataset by PDE3821, via
Roboflow Universe (https://universe.roboflow.com/pde3821-62doj/uno-card-recognition-software),
CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Crops were cut from the card
outlines and relabelled from colour+symbol to symbol only. The author name is as shown in
Roboflow Universe search results and has not yet been checked against the dataset page.

Additional real-photo training crops (symbol model), all CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/), cropped to single cards and relabelled to
symbol only (details in DATA_REPORT.md section 12):
- "UnoCards" by Hof University of Applied Sciences, via Roboflow Universe
  (https://universe.roboflow.com/hof-university-of-applied-sciences-5x05r/unocards-z8f0f).
  Everything outside the card outline was greyed out, so no people appear in the crops.
- "UNO-Card (Detection 2)" by testing-autolabeling, via Roboflow Universe
  (https://universe.roboflow.com/testing-autolabeling/detection-2-ts3nd).
- "Uno Card Detector" by visual-interfaces, via Roboflow Universe
  (https://universe.roboflow.com/visual-interfaces/uno-card-detector); phone photos only.
- "UnoCards" by allal, via Roboflow Universe
  (https://universe.roboflow.com/allal/unocards-txo1n-2kvgy); phone photos only.

Background textures for the synthetic composites: Describable Textures Dataset (DTD),
M. Cimpoi, S. Maji, I. Kokkinos, S. Mohamed and A. Vedaldi, "Describing Textures in the Wild",
CVPR 2014 (https://www.robots.ox.ac.uk/~vgg/data/dtd/), for research use.

Face check: OpenCV YuNet face detector (opencv_zoo, face_detection_yunet_2023mar.onnx, MIT).

This repo contains only the processing code; no images are redistributed.
