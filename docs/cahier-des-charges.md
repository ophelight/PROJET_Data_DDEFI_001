# Cahier des charges
## La question
Comment permettre au bureau de gestion des risques d'Indiassure (owner) d'anticiper les besoins de trésorerie liés aux réclamations d'assurance (decision), en minimisant le coût financier des erreurs de prévision (measure), à partir des précipitations mensuelles observées dans 98 villes indiennes (scope) ?
## 1. La décision
Informer la gestion du flux de trésorerie de l'entreprise pour pouvoir répondre aux réclamations arrivées. Une erreur compromet l'habilité des gestionnaires de la trésorerie, qui dépendent des informations relayées par le bureau de risques sous qui nous travaillons, de garder des niveaux sains de liquidité.
## 2. La cible
précipitation = quantité de pluie de prévu en mm ; prédite à la demande donné un mois ciblé dans le futur, dans un 12 mois. Demande d'autres données pour calculer le coût financier qui sera y associé. La vraie valeur est connue après la data choisie passée.
## 3. La métrique
Minimiser le coût financier des erreurs de prévision de trésorerie, exprimé en euros. Une liquidité insuffisante entraîne l'incapacité de payer toutes les réclamations ; une liquidité excessive coûte en valeur d'opportunité pour les mêmes fonds. Ce modèle sera utile si ce coût est inférieur à celui qu'un taux fixe de fonds par polices vendues. Nous validerons cela indirectement par l'écart entre les prédictions et les vrais précipitations calculé par erreur absolue moyenne.
## 4. Les garde-fous
Dans notre cas, les garde-fous ne sont pas nombreux. Nous n'avons pas de variable interdite, de personne à protéger ou de fuite, à condition que les prédictions soient faites strictement avec les données disponibles au moment de les faire. Compte tenu de la taille modérée du dataset, nous veillerons également à ne pas avoir une confiance excessive sur le modèele, et à évaluer si il est efficace pour toutes les situations à appliquer (toute ville, toute distance temporelle du mois ciblé pour le calcul...). La validation humaine restera obligatoire pour les décisions de trésorerie.
## 5. Les données
India Weather Dataset 2020-2025 (Kaggle, 2026) : 98 villes,
observations mensuelles de 2020 à 2025, 7056 lignes. Licence : Database Contents License (DbCL). https://www.kaggle.com/datasets/rosemeenshaikh/india-weather-dataset-2020-2025/data
Manque : vitesse du vent, contexte de phenomenes météreologiques en échelle globale. Pour l'analyse financière il manquerait également des informations sur les polices et les types de réclamations proposés par Indiassure.
## 6. Le plan
Naïf : régressions basées avec des méthodes d'arbres de décision, elasticnet et random forest.
Meilleur : LightGBM.
Lourd :TSFM.
Rôles : Données — nettoyage et exploration (Ophélie, décembre), Modèle — initialement le modèle Naïf (Laura, janvier), Revue — interprétations des résultats et surveillance de la bonne architecture du projet (Victorien, décembre), en rotation.
## Qui nous sommes
### La persona
Indiassure, assureur dans le domaine domestique (assurance de vie, de voiture, de domicile). Interlocuteur
et signataire : bureau de gestion de risques.
### Les vraies personnes
Laura Carmieletto Saran. : Élève en double diplôme avec l'Université de São Paulo ; PMO — gestion de projets ; ce track pour l'analyse de situations complexes ; Rugby, Débats.

Ophélie Samou. : Élève ingénieur en 3A — spécialisation actuariat, vise un métier de stratégie en risque ou actuariat ; ce track pour améliorer son traitement de données ; Photographie
  

Victorien Bigarré. : Data-Scientist spécialisé en optimisation ; R&D en IA pour l'énergie ou biotechnologie ; ce track pour emagasiner de l'expérience en datascience ; Salsa, Escalade, Éthique