"""One photo measures an object's outline, not its depth along the camera's line of sight (a bag lying flat seen from above: its
thickness): the AI shape guesses it (Hunyuan3D made a 15 mm snack bag 31 mm thick). With no measured size, the VLM is asked for it,
given the longest side (the scale) and the photo(s) (front, and back if there is one). Prints one line: the depth in mm.
Usage (env simfoundry, server): vlm_view_depth.py <object name> <longest side mm> <photo> [<photo> ...]"""
import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from sf_vlm import ask
name, L, imgs = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
txt = ask(f"{'These photos show' if len(imgs) > 1 else 'This photo shows'} a '{name}'{' (front and back)' if len(imgs) > 1 else ''}. Its longest side is {L:.0f} mm. "
          f"How thick is it along the camera's line of sight (lying flat seen from above: its height above the table at the thickest point; "
          f"seen from the front: its depth front to back)? Answer with the number of millimetres only, in exactly this format:\nthickness_mm: <number>", images=imgs, max_new_tokens=12)
m = re.search(r'([0-9]+(?:\.[0-9]+)?)', txt)
print(f'{float(m.group(1)):.1f}' if m else '0')
