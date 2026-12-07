# WWW 2025 MMCTR Challenge — Task 2: Multimodal CTR Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Task](https://img.shields.io/badge/WWW%202025-MMCTR%20Task%202-success.svg)]()
[![Policy](https://img.shields.io/badge/Constraint-Single%20Model%20Only-orange.svg)]()

Solution complète de prédiction du taux de clic (**CTR**) pour la **Task 2 du challenge WWW 2025 MMCTR** sur le jeu de données **MicroLens-1M**, reposant sur une architecture hybride multimodale  (**`MM_BST_DCNv2`**) et une calibration intra-session (**Post-Group Softmax**).


---

## 1. Vue d'ensemble de l'Architecture

Notre pipeline s'articule en **4 étapes** :

1. **Chargement & Assemblage à la volée (`MMCTRDataLoader`) :**
   * Lecture des interactions (`train.parquet` : 3,6M lignes, `valid.parquet` : 10k lignes, `test_unlabeled.parquet` : 379 142 lignes).
   * Troncature de l'historique utilisateur aux **50 dernières vidéos** vues (`max_len = 50`) avec génération d'un masque binaire (`1` = vidéo réelle, `0` = padding).
   * Lookup dynamique dans `item_info.parquet` (91 717 vidéos + index `0` de padding) pour récupérer les identifiants, les 5 tags et l'embedding multimodal pré-extrait (`item_emb_d128`, gelé / non-trainable).
2. **Feature Engineering sur GPU :**
   * **Normalisation $L_2$ :** projection des vecteurs `item_emb_d128` sur la sphère unitaire ($\hat{\mathbf{e}} = \mathbf{e} / \Vert{}\mathbf{e}\Vert{}_2$).
   * **5 Statistiques de Similarité Cosinus :** calculées entre la vidéo candidate et les 50 vidéos de l'historique (avec masquage du padding) : `max_cos`, `mean_cos`, `last_cos`, `sim_diff` (`max - mean`) et `hist_len_norm`.
   * **Gated Multimodal Fusion :** porte sigmoïde $\mathbf{g} = \sigma(\mathbf{W}[\mathbf{h}_{\text{id}}, \mathbf{h}_{\text{mm}}])$ équilibrant automatiquement les signaux collaboratifs (`item_id + tags`) et le contenu multimodal (`item_emb_d128`), particulièrement efficace pour les vidéos en *cold-start*.
3. **Modèle Hybride (`MM_BST_DCNv2`) :**
   * **Transformer Encoder + Encodage Positionnel :** capture les dépendances globales dans l'historique des 50 vidéos.
   * **Target Attention à 4 voies :** compare chaque vidéo historique $\mathbf{h}_k$ avec le candidat $\mathbf{t}$ via $[\mathbf{h}_k, \mathbf{t}, \mathbf{h}_k \odot \mathbf{t}, \mathbf{h}_k - \mathbf{t}]$.
   * **SENet + CrossNet-v2 + MLP :** pondère dynamiquement les 5 blocs d'information (`candidat`, `attention cible`, `récent`, `moyenne`, `contexte + 5 stats`) et calcule des croisements polynomiaux d'ordre élevé en parallèle d'un MLP.
   * **Entraînement :** perte `BCEWithLogitsLoss`, optimiseur `AdamW` (`lr=1e-3`, `weight_decay=1e-5`), *Warmup + Cosine Annealing* et *Early Stopping*.
4. **Calibration & Inférence Finale :**
   * **Post-Group Softmax :** normalisation des logits sur chaque session de 5 vidéos candidates :
     $$P_i = \frac{\exp(z_i)}{\sum_{j=1}^{5} \exp(z_j)}$$
   * Inférence déterministe (`model.eval()`, `shuffle=False`) sur les 379 142 lignes de test et export au format `prediction.csv.zip`.

![Architecture](architecture/architecture.png)

## 2. Vidéo de Présentation

La vidéo de présentation complète de l'approche et des résultats (`0.8811 AUC`) est disponible directement dans le dépôt :
 **[Télécharger / Voir la vidéo de présentation](architecture/video.mp4)**
---

## 3. Résultats sur Validation

Évaluation réalisée sur `valid.parquet` (10 000 interactions / 2 000 sessions de 5 candidats) :

| Modèle | Type | Validation AUC | Gain vs Baseline |
| :--- | :--- | :---: | :---: |
| **DIN** *(Baseline officielle)* | Modèle unique | `0.7605` | — |
| **`MM_BST_DCNv2` (Notre modèle)** | **Modèle unique** | **`0.8811`** | **`+0.1206` (+12,06 pts)** |

---

## 4. Structure du Dépôt

```text
├── README.md                  
├── requirements.txt           
├── .gitignore                 
├── assets/
│   └── architecture.png       
├── config/
│   └── dataset_config.yaml    
├── src/
│   ├── dataloader.py          
│   ├── model.py               
│   ├── train.py               
│   └── inference.py           
└── notebooks/
    └── mm-bst-dcnv2-final.ipynb  
```


## 5. Installation & Exécution

### 5.1 Installation des dépendances

``` bash
git clone [https://github.com/](https://github.com/)<votre-utilisateur>/WWW2025-MMCTR-Task2.git
cd WWW2025-MMCTR-Task2
pip install -r requirements.txt
```
### 5.2 Préparation des données
**Placez les fichiers officiels du dataset MicroLens_1M_x2 dans le dossier data/ :**

	- data/train.parquet

	- data/valid.parquet

	- data/test_unlabeled.parquet

	- data/item_info.parquet

### 5.3 Entraînement & Inférence
```bach
# 1. Entraîner le modèle unique MM_BST_DCNv2
python src/train.py --config config/dataset_config.yaml

# 2. Générer le fichier de soumission calibré
python src/inference.py --checkpoint checkpoints/best_mm_bst_dcnv2.pt --output prediction.csv.zip
```
