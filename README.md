## Intro

This project provides scripts inspired by [coral.ai](https://coral.ai) to setup and run on MacOS.

## Setup

**Clone and setup**

1. Clone this repository (`git clone https://github.com/Smiril/tflite-model-creator.git`)
2. Run script `./setup.sh` to create virtual env and install necessary Python dependencies. This may take several minutes to run.

Now you can put your `data_train.jpeg/jpg/png/bmp` and `data_validate.jpeg/jpg/png/bmp` files into the `image/` dir and start running the script.
For 100 species make in `image/train` and `image/validate` 100 sub dirs for each species once.


## Run the Code
```
python3 creator.py --num_classes 7 --image_width 115 --image_heigth 170 --batch_size 32 --epochs 100 --output_model_path output
```

```
python3 model-converter.py --input_model model.h5 --output_model_path output/mod.tflite --image_width 115 --image_heigth 170 --calib_dir ./image
```

## Links

```
https://github.com/Smiril/coral-ai-edge-tpu-video-watcher.git
```
