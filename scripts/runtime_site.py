"""sitecustomize for Shamwari's bundled Python runtime (built into runtime/sitecustomize.pyc by build_dist.py).

The embeddable runtime's ._pth file isolates it from any other Python on the PC, but it also stops Python from
putting the script's folder on sys.path, so scripts the agent writes couldn't import their own modules.
"""
import os
import site
import sys

# Stay sealed off from packages installed for the user's own Python.
if site.USER_SITE in sys.path:
    sys.path.remove(site.USER_SITE)
site.ENABLE_USER_SITE = False

# Usual Python behaviour: `python hello.py` searches hello.py's folder first; -c, -m and the REPL the current folder.
script = sys.argv[0] if sys.argv else ""
sys.path.insert(0, os.getcwd() if script in ("", "-c", "-m") else os.path.dirname(os.path.abspath(script)))
