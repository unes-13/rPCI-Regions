"""
rPCI-Regions : application web qui colorie les 13 régions du PCI sur un scanner abdominal.
Modèle : Gort et al. 2026 (https://github.com/PieterGort/rpci-region-segmentation, licence MIT).
Usage recherche uniquement, pas d'usage clinique.
"""
import os, glob, shutil, tempfile, zipfile, subprocess
import numpy as np
import nibabel as nib
import pandas as pd
import torch
import gradio as gr
import matplotlib

# ---------------------------------------------------------------- réglages
ICI = os.path.dirname(os.path.abspath(__file__))
for var in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
    os.environ.setdefault(var, os.path.join(ICI, var))
    os.makedirs(os.environ[var], exist_ok=True)
MODELE = os.path.join(os.environ["nnUNet_results"], "Dataset101_PM", "nnUNetTrainer__nnUNetPlans__3d_lowres")
URL_MODELE = ("https://github.com/PieterGort/rpci-region-segmentation/releases/download/"
              "rpci-nnunet-101-v0.1.0/Dataset101_PM.zip")
GPU = torch.cuda.is_available()

# télécharge le modèle de Gort 2026 au premier lancement (1,1 Go)
if not os.path.isdir(MODELE):
    import urllib.request
    from nnunetv2.model_sharing.model_import import install_model_from_zip_file
    zip_local = os.path.join(ICI, "Dataset101_PM.zip")
    print("Téléchargement du modèle (1,1 Go), une seule fois...")
    urllib.request.urlretrieve(URL_MODELE, zip_local)
    install_model_from_zip_file(zip_local)
    os.remove(zip_local)

REGIONS = ["0 - Centrale", "1 - Hypochondre droit", "2 - Épigastre", "3 - Hypochondre gauche",
           "4 - Flanc gauche", "5 - Fosse iliaque gauche", "6 - Pelvis", "7 - Fosse iliaque droite",
           "8 - Flanc droit", "9 - Jéjunum proximal", "10 - Jéjunum distal",
           "11 - Iléon proximal", "12 - Iléon distal"]
_cmap = matplotlib.colormaps["tab20"].resampled(14)
COULEURS = (np.array([_cmap(i)[:3] for i in range(14)]) * 255).astype(np.uint8)  # label 1..13

# ---------------------------------------------------------------- modèle (chargé une seule fois)
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO

predicteur = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=GPU,
                             device=torch.device("cuda" if GPU else "cpu"), verbose=False,
                             verbose_preprocessing=False, allow_tqdm=False)
predicteur.initialize_from_trained_model_folder(
    MODELE, use_folds=(0, 1, 2, 3, 4) if GPU else (0,), checkpoint_name="checkpoint_final.pth")


# ---------------------------------------------------------------- outils
def preparer_entree(chemin, dossier):
    """Accepte un .nii/.nii.gz ou un .zip de série DICOM ; renvoie un .nii.gz."""
    if chemin.endswith((".nii", ".nii.gz")):
        sortie = os.path.join(dossier, "scanner_0000.nii.gz")
        nib.save(nib.load(chemin), sortie)
        return sortie
    if chemin.endswith(".zip"):
        d = os.path.join(dossier, "dicom"); c = os.path.join(dossier, "conv")
        os.makedirs(c, exist_ok=True)
        zipfile.ZipFile(chemin).extractall(d)
        subprocess.run(["dcm2niix", "-z", "y", "-f", "serie_%s", "-o", c, d], capture_output=True)
        series = sorted(glob.glob(os.path.join(c, "*.nii.gz")), key=os.path.getsize)
        if not series:
            raise gr.Error("Aucune série DICOM lisible dans le .zip.")
        return series[-1]
    raise gr.Error("Format non reconnu : envoyez un .nii.gz ou un .zip DICOM.")


def vue(a):  # convention radiologique : antérieur en haut, droite du patient à gauche
    return np.fliplr(np.rot90(a))


def superposer(ct2d, sg2d, aspect=1.0):
    g = (np.clip((ct2d + 150) / 400, 0, 1) * 255).astype(np.uint8)
    rgb = np.stack([g] * 3, -1)
    m = sg2d > 0
    rgb[m] = (0.55 * rgb[m] + 0.45 * COULEURS[sg2d[m]]).astype(np.uint8)
    if aspect != 1.0:  # étire verticalement pour respecter l'épaisseur de coupe
        rep = max(1, int(round(aspect)))
        rgb = np.repeat(rgb, rep, axis=0)
    k = max(1, 480 // max(rgb.shape[:2]))  # agrandit les petits scanners pour l'affichage
    return np.repeat(np.repeat(rgb, k, axis=0), k, axis=1)


def legende_html(df):
    lignes = "".join(
        f"<tr><td><span style='display:inline-block;width:14px;height:14px;background:rgb{tuple(int(v) for v in COULEURS[i + 1])};"
        f"border-radius:3px'></span></td><td>{r}</td><td style='text-align:right'>{v}</td></tr>"
        for i, (r, v) in enumerate(zip(df["Région PCI"], df["Volume (mL)"])))
    return ("<table style='font-size:14px'><tr><th></th><th>Région PCI</th><th>Volume (mL)</th></tr>"
            f"{lignes}</table>")


# ---------------------------------------------------------------- analyse
def analyser(fichier, progress=gr.Progress()):
    if fichier is None:
        raise gr.Error("Déposez d'abord un scanner.")
    tmp = tempfile.mkdtemp()
    progress(0.1, desc="Lecture du scanner")
    entree = preparer_entree(fichier if isinstance(fichier, str) else fichier.name, tmp)

    progress(0.3, desc="L'IA colorie les régions (1 à 5 min)")
    io = SimpleITKIO()
    img, props = io.read_images([entree])
    seg = predicteur.predict_single_npy_array(img, props, None, None, False)
    sortie_seg = os.path.join(tmp, "regions_PCI.nii.gz")
    io.write_seg(seg, sortie_seg, props)

    progress(0.9, desc="Préparation de l'affichage")
    ct_img = nib.as_closest_canonical(nib.load(entree))
    sg_img = nib.as_closest_canonical(nib.load(sortie_seg))
    ct, sg = ct_img.get_fdata().astype(np.float32), np.asarray(sg_img.dataobj).astype(np.uint8)
    zooms = sg_img.header.get_zooms()
    ml = float(np.prod(zooms)) / 1000
    df = pd.DataFrame({"Région PCI": REGIONS,
                       "Volume (mL)": [int(round((sg == k).sum() * ml)) for k in range(1, 14)]})
    csv = os.path.join(tmp, "volumes_regions.csv"); df.to_csv(csv, index=False)

    aspect = zooms[2] / zooms[0]
    coronale = superposer(vue(ct[:, ct.shape[1] // 2, :]), vue(sg[:, sg.shape[1] // 2, :]), aspect)
    zs = np.where(sg.any(axis=(0, 1)))[0]
    z = int(zs[len(zs) // 2]) if len(zs) else ct.shape[2] // 2
    axiale = superposer(vue(ct[:, :, z]), vue(sg[:, :, z]))
    etat = {"ct": ct, "sg": sg}
    curseur = gr.Slider(minimum=0, maximum=ct.shape[2] - 1, step=1, value=z, visible=True,
                        label="Faire défiler les coupes axiales (bas → haut)")
    return axiale, coronale, legende_html(df), [sortie_seg, csv], etat, curseur


def changer_coupe(z, etat):
    if not etat:
        return None
    z = int(z)
    return superposer(vue(etat["ct"][:, :, z]), vue(etat["sg"][:, :, z]))


# ---------------------------------------------------------------- interface
with gr.Blocks(title="rPCI-Regions") as app:
    gr.Markdown(
        "# rPCI-Regions\n"
        "Déposez un scanner abdominal **au temps portal** (`.nii.gz`, ou `.zip` d'une série DICOM). "
        "L'IA colorie les **13 régions du PCI** (modèle de Gort et al. 2026). "
        "Elle ne détecte pas les nodules.  \n"
        "⚠️ Outil de recherche, pas d'usage clinique. N'envoyez que des scanners **anonymisés**."
        + ("" if GPU else "  \n*Mode sans GPU : un seul modèle, environ 3 minutes par scanner.*"))
    with gr.Row():
        with gr.Column(scale=1):
            fichier = gr.File(label="Scanner", file_types=[".gz", ".nii", ".zip"])
            bouton = gr.Button("Analyser", variant="primary")
            legende = gr.HTML()
            telechargements = gr.File(label="Résultats à télécharger", file_count="multiple")
        with gr.Column(scale=2):
            with gr.Row():
                im_axiale = gr.Image(label="Coupe axiale", type="numpy")
                im_coronale = gr.Image(label="Coupe coronale", type="numpy")
            curseur = gr.Slider(visible=False)
    etat = gr.State()
    bouton.click(analyser, [fichier], [im_axiale, im_coronale, legende, telechargements, etat, curseur])
    curseur.change(changer_coupe, [curseur, etat], [im_axiale])

if __name__ == "__main__":
    import sys
    app.launch(share="--share" in sys.argv)
