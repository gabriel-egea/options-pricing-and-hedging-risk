# Architecture de la v2

## Le principe

Un prix se calcule toujours à partir de trois objets indépendants :

| Objet | Question à laquelle il répond | Exemples |
|---|---|---|
| **Produit** (`products/`) | Que paie le contrat, et quand ? | option européenne, barrière, asiatique, autocall |
| **Modèle** (`models/`) | Comment bouge le sous-jacent sous Q ? | GBM, vol locale, Heston, SABR |
| **Méthode** (`methods/`) | Comment calcule-t-on E^Q[e^{-rT} payoff] ? | formule fermée, arbre, EDP, Monte-Carlo, Fourier |

Avec cette séparation, n'importe quelle méthode valide peut pricer n'importe quel produit. On obtient la validation croisée gratuitement : le même produit, le même modèle et trois méthodes différentes doivent donner le même prix.

Dans l'ancien code (`src/options_pricing/`), les trois étaient mélangés. Par exemple, `barrier_option` contenait le payoff, la simulation du GBM et la moyenne Monte-Carlo. Le GBM était codé quatre fois.

## Les dossiers

```
src/derivatives/
  products/     ce que paie le contrat
  models/       la dynamique du sous-jacent
  methods/      le calcul de l'espérance
  greeks/       sensibilités génériques (bump and reprice, pathwise)
  hedging/      stratégies de couverture et P&L explain
  structuring/  vue client, candidats, résolution au pair, scénarios
tests/v2/       une fiche de tests par séance
docs/           une page par sujet : Idée, Maths, Code, Preuve
docs/seances/   la fiche de chaque séance
experiments/    un script par chiffre ou figure du README
```

## Le rôle de l'ancien code

`src/options_pricing/` reste en place jusqu'à la fusion de la v2. Il sert d'**oracle** : les tests de la v2 comparent tes nouveaux prix aux siens. Quand la v2 fait au moins autant que l'ancien code (après la séance consacrée à la volatilité implicite), il est retiré.

## Règle de travail

Une séance = une fiche dans `docs/seances/`, un fichier de tests dans `tests/v2/`, un ou plusieurs commits. On ne passe à la séance suivante que lorsque tous les tests de la séance en cours passent.
