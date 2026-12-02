# How far away is far enough?

Two identical blocks, 2 units apart, and a level camera. Move the camera back: it zooms in as it goes, so the near
block keeps the same height in the picture. Watch what happens to the far block. It uses the perspective projection
from Module 3, Lecture 1: y = f Y / Z.

Not yet in a course. It is planned as a Module 3, Lecture 1 interactive, after the segment that covers parallel
projection.

## Open in your browser

- [3D version](https://codey-m.github.io/cv_nlp/demos/dolly_zoom/widget-dolly-zoom-3d.html): turn the scene by
  dragging, or with the arrow keys once it has focus.

Until the demo is published, review it from a local server: run `python3 -m http.server` in the `CV_NLP_Labs`
folder and open `http://localhost:8000/demos/dolly_zoom/widget-dolly-zoom-3d.html`.

It loads Three.js from this site's shared copy in `widgets/lib/three-r186/`, so review it from its link: a downloaded
copy cannot load it, and shows a view from above and a drawn picture instead.
