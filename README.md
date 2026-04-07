# VisualFinder

Find a specific lost items in a video

The goal of this repository is to use transfer learning to make YOLO models detect a specific item of your choice.

![alt text](results/item_found_demo_5.gif)



## How To Use:

Read `instruction.md` to find out how to use the repository.

In broad terms:

* Take a few videos of your item, from several angles and ideally you will have videos with:
 
    * several lighting conditions
    * several orientations/rotations
    * several backgrounds (cleaner and messier)

* Manually label them

    * start with manually label them in platforms like CVAT
    * you may train a "weaker" model next
    * and use this model (and `auto_label.py`) to label them automatically

* Train the "true" model

    * use `train.py` to perform the transfer learning

* Run the model on the target video

    * run `demonstrate_scan.py`

