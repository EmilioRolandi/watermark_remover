How to use this programm.

Requisites: 
-Python
-A gcc compiler installed
-Windows
-The watermark should be somewhat transparent (not fully opaque)
 and from one color. 


Run python paint_remover.py

A window will open asking you to select some .mp4 file. 

Once you do, a window will open showing the edges of first frame of your video. You can remove edges by pressing 'e' and add edges by pressing 'd'. You should select the black parts 
that are inside the watermarks. 

You can zoom in and out by scrolling, and use ctrl-z to undo moves. 

Once you are done, you can press 'k'. The first frame will show up and the watermark parts will be marked in blue. You can modify it. 
To select some part of the image as watermark, left click it. To remove some part from the watermark area, right click it. You can change the brush size. Press "e" to increase it and "d" to decrease it. 

Once you are done, press l. The programm will do some calculations and a few seconds later, you a few images will appear to you. If the image looks like the watermark was properly removed, press "a" (accept). Otherwise, press "r" (reject) until a decent image appears. 

Once you press a (accept), the watermark removal from the video will begin. You will see the progress (20% completed, 30% completed, ...) in the terminal. Finally, you will see "Video processing complete! Output saved to [your file name]"

Important: 
Please familiarize yourself with wether you are allowed to use this programm. 


