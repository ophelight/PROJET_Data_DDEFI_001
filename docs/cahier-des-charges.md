# Cahier des charges
## La question
Comment fournir au bureau de risques une prédiction — connaissant la situation antérieure — du comportement météorologique de précipitation dans une ville en Inde pour determiner les réclamations d'assurance à être payées, permettant un flux de trésorerie aussi souple que nécessaire.
## 1. La décision
Informer la gestion du flux de trésorerie de l'entreprise pour pouvoir répondre aux réclamations arrivées. Une erreur compromet l'habilité des gestionnaires de la trésorerie, qui dépendent des informations relayées par le bureau de risques sous qui nous travaillons, de garder des niveaux sains de liquidité.
## 2. La cible
Target = quantité de pluie de prévu ; prédite à la demande. Demande d'autres données pour calculer le coût financier qui sera y associé.
## 3. La métrique
Précision des prévisions, surtout pour les évenements extrêmes qui engendrent une dépense plus importante pour les assureurs.
## 4. Les garde-fous
Dans notre cas, les garde-fous ne sont pas nécessaires. Nous n'avons pas de variable interdite, de personne à protéger ou de fuite.
## 5. Les données
India Weather Dataset 2020-2025 (Kaggle, 2026) : 98 villes,
observations mensuelles de 2020 à 2025, 7057 lignes. Licence : Database Contents License (DbCL). https://www.kaggle.com/datasets/rosemeenshaikh/india-weather-dataset-2020-2025/data
Manque : vitesse du vent, contexte de phenomenes météreologiques en échelle macro.
## 6. Le plan
Naïf : régressions basées avec des méthodes d'arbres de décision, elasticnet et random forest.
Meilleur : LightGBM.
Lourd :TSFM.
Rôles : Données, Modèle, Revue, en rotation.
## Qui nous sommes
### La persona
Indiassure, assureur dans le domaine domestique (assurance de vie, de voiture, de domicile). Interlocuteur
et signataire : bureau de gestion de risques.
### Les vraies personnes
Laura Carmieletto Saran. : Élève en double diplôme avec l'Université de São Paulo ; gestion de projets ; ce track pour l'analyse de situations complexes ; Rugby, Débats.

Ophélie Samou. : Élève ingénieur en 3A — spécialisation actuariat, vise un métier de stratégie en risque ou actuariat ; ce pour améliorer mon traitement de données ; Photographie
  

Victorien Bigarré. : Data-Scientist spécialisé en optimisation ; R&D en IA pour l'énergie ou biotechnologie ; ce track pour emagasiner de l'expérience en datascience ; Salsa, Escalade, Ethique