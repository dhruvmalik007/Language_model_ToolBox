import os
from typing import List, Tuple
import pandas as pd
import json
import uuid
import base64

try:
    from Bio.PDB import MMCIFParser
except Exception:
    MMCIFParser = None

try:
    import py3Dmol
except Exception:
    py3Dmol = None


def find_cif_files(dir_path: str) -> List[str]:
    files = []
    for root, _, fnames in os.walk(dir_path):
        for f in fnames:
            if f.lower().endswith(".cif"):
                files.append(os.path.join(root, f))
    return sorted(files)


def parse_cif_stats(cif_path: str) -> Tuple[pd.DataFrame, str, str]:
    if MMCIFParser is None:
        return pd.DataFrame(), "Biopython not installed", ""
    parser = MMCIFParser(QUIET=True)
    structure_id = os.path.basename(cif_path)
    structure = parser.get_structure(structure_id, cif_path)

    n_models = len(list(structure.get_models()))
    chains = set()
    residues = 0
    atoms = 0
    for model in structure:
        for chain in model:
            chains.add(chain.id)
            for res in chain:
                residues += 1
                for atom in res:
                    atoms += 1
    data = [{
        "File": cif_path,
        "Models": n_models,
        "Chains": len(chains),
        "Residues": residues,
        "Atoms": atoms,
    }]
    df = pd.DataFrame(data)

    # Build robust embed using a sandboxed iframe with data URI, so Gradio doesn't need to allow scripts
    with open(cif_path, "r") as f:
        cif_txt = f.read()
    cif_js_literal = json.dumps(cif_txt)
    viewer_id = f"viewer-{uuid.uuid4().hex}"
    cdns = [
        "https://3Dmol.org/build/3Dmol-min.js",
        "https://unpkg.com/3dmol@latest/build/3Dmol-min.js",
        "https://cdn.jsdelivr.net/npm/3dmol@latest/build/3Dmol-min.js",
    ]
    cdns_js = json.dumps(cdns)
    inner_html = f"""
    <!doctype html>
    <html>
    <head>
        <meta charset=\"utf-8\" />
        <style>html,body,#container{{width:100%;height:100%;margin:0;padding:0}}</style>
    </head>
    <body>
      <div id=\"{viewer_id}\" style=\"width:100%;height:100%;position:relative;\"></div>
      <script>
      (function(){{
        const targetId = {json.dumps(viewer_id)};
        const cifData = {cif_js_literal};
        const cdns = {cdns_js};
        function loadScript(src){{return new Promise((res,rej)=>{{const s=document.createElement('script');s.src=src;s.async=true;s.onload=()=>res();s.onerror=()=>rej();document.head.appendChild(s);}});}}
        (async()=>{{
          let loaded=false; for (let i=0;i<cdns.length;i++){{try{{await loadScript(cdns[i]); if(window.$3Dmol){{loaded=true;break;}}}}catch(e){{}}}}
          const el=document.getElementById(targetId);
          if(!loaded){{el.innerHTML='Failed to load 3Dmol.js';return;}}
          const viewer=window.$3Dmol.createViewer(el,{{backgroundColor:'white'}});
          try{{viewer.addModel(cifData,'mmcif');viewer.setStyle({{}},{{cartoon:{{color:'spectrum'}}}});viewer.zoomTo();viewer.render();}}
          catch(err){{el.innerHTML='3Dmol render error: '+String(err);}}
        }})();
      }})();
      </script>
    </body>
    </html>
    """
    b64 = base64.b64encode(inner_html.encode("utf-8")).decode("ascii")
    html = f"<iframe src=\"data:text/html;base64,{b64}\" style=\"width:100%;height:480px;border:0\" loading=\"lazy\"></iframe>"
    info = f"Parsed {os.path.basename(cif_path)}"
    return df, info, html
