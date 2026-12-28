# Algeria · ERA5-Land · 2015–2025

## Français

- [Rapport en français](Rapport_FR/main.pdf) et [source LaTeX](Rapport_FR/main.tex)
- [Rapport en anglais](Report_EN/main_EN.pdf) et [source LaTeX](Report_EN/main_EN.tex)
- [Notebook exécuté](Algerie_ERA5_Land.ipynb) et [lecture sans Jupyter](Algerie_ERA5_Land.html)

Les deux rapports utilisent les mêmes calculs. Le notebook, les commentaires du script Python et les intitulés des fichiers de résultats sont en français. Les figures du rapport anglais sont reproduites à partir des mêmes données. Pour reconstruire un PDF, lancer pdfLaTeX deux fois dans le dossier du rapport sur le fichier .tex correspondant. Les images nécessaires sont fournies.

Les données initiales figurent dans data/. Les scores, les prévisions et les partitions annuelles sont dans results/. Le tableau 40 contient les contrôles du notebook. Les résultats d'origine sont inclus. Une nouvelle exécution les réécrira.

La référence 4 décrit l'anomalie des cumuls de septembre 2022 à février 2024. [Avis officiel de l'ECMWF](https://forum.ecmwf.int/t/issue-affecting-era5-land-monthly-averaged-reanalysis-for-the-period-september-2022-to-february-2024/2370).

## English

- [English report](Report_EN/main_EN.pdf) and [LaTeX source](Report_EN/main_EN.tex)
- [French report](Rapport_FR/main.pdf) and [LaTeX source](Rapport_FR/main.tex)
- [Executed notebook](Algerie_ERA5_Land.ipynb) and [offline HTML](Algerie_ERA5_Land.html)

Both reports use the same calculations. The shared notebook, Python comments and result labels are in French. The English figures use the same underlying data. To rebuild either report, run pdfLaTeX twice on its .tex file in the corresponding folder. The required figures are included.

The raw data are in data/. The results/ folder contains metrics, predictions, annual cluster assignments and the notebook checks in table 40. Running the notebook again will overwrite the saved results.

## Reproduction · Python 3.13

Extraire l'archive et ouvrir un terminal à la racine du projet. Pour refaire les calculs, exécuter toutes les cellules dans l'ordre.

Extract the archive and open a terminal at the project root. To reproduce the calculations, run all notebook cells in order.

~~~sh
python -m pip install -r requirements.txt
python -m jupyter lab Algerie_ERA5_Land.ipynb
~~~

Pour recréer uniquement les huit figures anglaises à partir des données et des résultats fournis, exécuter la commande suivante. To regenerate only the eight English figures from the provided data and results, run the following command.

~~~sh
python Report_EN/plot_report.py
~~~
