"""A name SAM3 can find: the object's name as given may be a product name SAM3 does not know (it found nothing in almost every
frame). The pipeline's VLM looks at a few photos of THIS capture and gives a short common noun phrase for what the object
looks like (e.g. 'black circuit board with fan'); SAM3 is then asked with that. Prints one line: the phrase.
Usage (env simfoundry, server): sam_name_vlm.py <object name> <photo> [<photo> ...]"""
import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from sf_vlm import ask
cat, imgs = sys.argv[1], sys.argv[2:]
txt = ask(f"These photos show a '{cat}' on a table. Describe the object itself (not the table) as a short common English noun phrase "
          f"of 2 to 5 words that an image segmentation model would recognise, naming what it looks like (shape, colour, kind of thing), "
          f"not a brand or product name. Answer with the phrase only.", images=imgs, max_new_tokens=20)
p = re.sub(r'[^a-z0-9 \-]', '', txt.strip().lower().splitlines()[0]).strip()
print(p or cat)
