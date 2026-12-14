# Cahier des charges
## La question
Comment prédire, connaissant la situation antérieure, le comportement météorologique de précipitation dans une ville en Inde pour determiner les réclamations d'assurance à être payées.
## 1. La décision
Gérer le flux de trésorerie et la liquidité de l'entreprise pour pouvoir répondre aux réclamations arrivées. 
## 2. La cible
Target = milimètres de pluie de prévu ; prédite à la demande. Demande d'autres données pour calculer le coût financier qui sera y associé.
## 3. La métrique
Précision des prévisions, surtout pour les évenements extrêmes qui engendrent une dépense plus importante pour les assureurs.
## 4. Les garde-fous
Dans notre cas, les garde-fous ne sont pas nécessaires. Nous n'avons pas de donnée sensible, sigileuse ou associable à des individus.
## 5. Les données
India Weather Dataset 2020-2025 (Kaggle, 2026) : 98 villes,
observations mensuelles. Licence : Database Contents License (DbCL).
Manque : vitesse du vent, contexte de phenomenes météreologiques en échelle macro.
## 6. Le plan
Naïf : régressions basées avec des méthodes d'arbres de décision, elasticnet et random forest.
Meilleur : régression logistique (jalon 2).
Lourd : LightGBM (présentation finale).
Rôles : Données, Modèle, Revue, en rotation.
## Qui nous sommes
### La persona
Indiassure, assureur dans le domaine domestique (assurance de vie, de voiture, de domicile). Interlocuteur
et signataire : bureau de gestion de risques.
### Les vraies personnes
Laura Carmieletto Saran. : Élève-ingénieure en double diplôme avec l'Université de São Paulo, stage en gestion de projets ; analyste risque ;
  ce track pour le crédit ; les échecs.
Ophélie Samou. : Élève ingénieur en 3A — spécialisation actuariat, vise un métier de stratégie en risque ou actuariat ; ce pour améliorer mon traitement de données ;Centre d’intérêt : photographie
  

Victorien Bigarré. : Data-Scientist spécialisé en optimisatio , stage en Optimisation & Data Science dans l'électricité ; R&D en IA pour l'énergie ou biotechnologie ; Le projet m'intéresse car les times series sont un enjeux important de l'IA, et celles utilisées par le climat particulièrement ; ce track pour emagasiner de l'expérience en datascience ; Centre d'intérêt : Salsa, Escalade, Ethique