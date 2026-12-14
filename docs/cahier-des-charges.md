# Cahier des charges
## La question
Comment prédire, connaissant la situation antérieure, le comportement météorologique de précipitation dans une ville en Inde pour determiner les réclamations d'assurance à être payés.
 

#Quelles demandes de crédit du mois le chargé d'octroi doit-il
envoyer en revue manuelle pour réduire les impayés sans refuser
davantage de clients solvables ?
## 1. La décision
Gérer la liquidité   

Le chargé d'octroi, à chaque demande : accorder, refuser ou
revue manuelle. Un impayé coûte bien plus qu'un client solvable
refusé ; le ratio se fixe avec le directeur des risques.
## 2. La cible
TARGET = 1 si difficultés de paiement sur les premières
échéances (définition de Home Credit) ; prédite à la demande,
connue après plusieurs échéances. Ne capture ni la perte
en euros, ni les défauts tardifs.
## 3. La métrique
AUC ROC (métrique du concours) et PR-AUC ; métier : coût
attendu par dossier au seuil. Utile s'il bat la règle actuelle
## 4. Les garde-fous
Genre (CODE_GENDER) exclu ; âge audité (non-discrimination) ;
aucune variable postérieure à la demande ; pas de données
nominatives ; décision finale humaine (scoring de crédit des
particuliers : haut risque, AI Act, annexe III).
## 5. Les données
Home Credit Default Risk (Kaggle, 2018) : ~307 000 demandes,
bureau, demandes précédentes. Licence : règles du concours.
Manque : montants récupérés, contexte économique.
## 6. Le plan
Naïf : seuil sur un score externe (EXT_SOURCE).
Meilleur : régression logistique (jalon 2).
Lourd : LightGBM (présentation finale).
Rôles : Données, Modèle, Revue, en rotation.
## Qui nous sommes
### La persona
Aurore Data Conseil, cabinet de conseil en données (fictif),
mandaté par la direction des risques d'un prêteur de crédit à
la consommation (clients peu ou pas bancarisés). Interlocuteur
et signataire : le directeur des risques.
### Les vraies personnes
A. : master de finance, stage en banque ; analyste risque ;
  ce track pour le crédit ; les échecs.
B. : …   C. : …