# rPCI-Regions

Application web qui colorie automatiquement les **13 régions du Peritoneal Cancer Index (PCI)** sur un scanner abdominal au temps portal.

Elle s'appuie sur le modèle d'IA publié par **Gort et al. 2026** (nnU-Net, Dice 0,84), qui utilise les limites radiologiques des régions définies par le consensus Delphi de Tops-Welten et al. 2025.

> ⚠️ **Outil de recherche, sans usage clinique.** L'application colorie les régions : elle ne détecte pas les nodules et ne calcule pas le PCI. N'utilisez que des scanners anonymisés.

![Aperçu](apercu.png)

## Ce que fait l'application
1. Vous déposez un fichier :
   - **le vrai scanner (recommandé)** : DICOM (`.zip` ou fichiers `.dcm`), NIfTI (`.nii.gz`), MHA ou NRRD ;
   - **mode expérimental** : une vidéo du défilement des coupes (mp4, mov, avi, gif…) ou une série d'images (png, jpg, ou un `.zip` d'images), avec la largeur du patient et la hauteur couverte. Le résultat est approximatif.
   - Une seule photo et les fichiers audio sont refusés, avec une explication.
2. L'IA découpe l'abdomen en 13 régions PCI.
3. Vous voyez les coupes axiale et coronale coloriées, avec un curseur pour faire défiler les coupes.
4. Vous téléchargez le fichier des régions (`regions_PCI.nii.gz`) et le tableau des volumes (`volumes_regions.csv`).

## Lancer l'application
[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/unes-13/rPCI-Regions/blob/main/rPCI_App_Colab.ipynb)

**Sur Google Colab (gratuit, sans installation) :** cliquez sur le bouton ci-dessus et exécutez les cellules. Un lien public `https://xxxx.gradio.live` s'affiche ; il reste valable 72 heures.

**En ligne en permanence :** le dossier `huggingface_space/` est prêt à être déposé dans un Space Hugging Face (Gradio).

**Sur un ordinateur :**
```bash
pip install -r requirements.txt
python app.py
```
Puis ouvrez http://127.0.0.1:7860 dans le navigateur. Au premier lancement, le modèle (1,1 Go) est téléchargé automatiquement. Sans carte graphique NVIDIA, l'analyse prend environ 3 minutes par scanner.

## Régions
| N° | Région | N° | Région |
|---|---|---|---|
| 0 | Centrale | 7 | Fosse iliaque droite |
| 1 | Hypochondre droit | 8 | Flanc droit |
| 2 | Épigastre | 9 | Jéjunum proximal |
| 3 | Hypochondre gauche | 10 | Jéjunum distal |
| 4 | Flanc gauche | 11 | Iléon proximal |
| 5 | Fosse iliaque gauche | 12 | Iléon distal |
| 6 | Pelvis | | |

## Références
- Gort PC, Ewals LJS, Tops-Welten MW, et al. Deep learning-based segmentation of peritoneal cancer index regions from CT imaging. *Int J Comput Assist Radiol Surg*. 2026. doi:10.1007/s11548-026-03796-9. Code : https://github.com/PieterGort/rpci-region-segmentation
- Tops-Welten MW, et al. Defining region boundaries to assess the peritoneal cancer index on imaging: a Delphi study. *Eur Radiol*. 2025. doi:10.1007/s00330-025-11762-3
- Isensee F, et al. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nat Methods*. 2021.

## Licence
MIT. Le modèle reste la propriété de ses auteurs (Gort et al.) ; citez leur article si vous utilisez cet outil.
