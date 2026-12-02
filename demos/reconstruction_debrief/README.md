# Where would you look to tell them apart?

Two 3D reconstructions of the same photo from the Lab 3 simple-world solver: one from the full system, and one solved
without the contact constraints. From the camera that took the photo they look identical. Turn the view to find where
they differ.

Not yet in a course. It is planned as a Module 4, Lecture 4.3 interactive, after the segment on recovering 3D shape
from a single image.

## Open in your browser

- [3D version](https://codey-m.github.io/cv_nlp/demos/reconstruction_debrief/widget-reconstruction-debrief-3d.html):
  drag either panel to turn both, or use the arrow keys once the panels have focus.

Until the demo is published, review it from a local server: run `python3 -m http.server` in the `CV_NLP_Labs` folder
and open `http://localhost:8000/demos/reconstruction_debrief/widget-reconstruction-debrief-3d.html`. It loads Three.js
from this site's shared copy in `widgets/lib/three-r186/`; a downloaded copy shows two fixed views instead.

`debrief-data.json` is written by `CV_NLP/lab-design/lab3/export_debrief.py`; do not edit it by hand. The photo is
Antonio Torralba's, from the 6.869 simple-world exercise.
