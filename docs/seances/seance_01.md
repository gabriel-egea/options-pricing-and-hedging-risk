# Séance 1 : produit, modèle, formule fermée

Chapitres du guide : 1 (absence d'arbitrage), 2 (GBM et correction d'Itô), 3 (formule de Black-Scholes), 5 (Greeks).

## Objectif

Coder les trois premiers objets de l'architecture et vérifier qu'ensemble ils redonnent exactement les prix et les Greeks de l'ancien code.

## Avant de coder : refaire de mémoire, sur papier

1. Pourquoi le prix d'une option est E^Q[e^{-rT} payoff]. Exemple à une période : action à 100, qui vaut 120 ou 80, call de strike 100, taux nul. Retrouver Δ = 0,5 et un prix de 10.
2. La solution du GBM, S_T = S_0 exp((r − q − σ²/2)T + σ√T Z), et l'origine du −σ²/2.
3. La formule du call : région d'exercice Z > −d₂, terme (B) par symétrie, terme (A) en complétant le carré.
4. Le delta du call en utilisant l'identité S e^{−qτ} φ(d₁) = K e^{−rτ} φ(d₂).

Si l'un des quatre bloque, relire le chapitre correspondant avant de coder.

## Fichiers à compléter

Les signatures sont déjà en place. Il faut remplacer chaque `raise NotImplementedError`.

### 1. `src/derivatives/products/vanilla.py`

`EuropeanOption.payoff(spot)` :
- accepte un nombre ou un tableau numpy de prix finaux ;
- renvoie max(S − K, 0) pour `kind="call"` et max(K − S, 0) pour `kind="put"` ;
- lève `ValueError` pour tout autre `kind`.

### 2. `src/derivatives/models/gbm.py`

- `forward(t)` : S₀ e^{(r−q)t}.
- `discount(t)` : e^{−rt}.
- `terminal(t, z)` : le prix à la date t pour un tableau de gaussiennes z, sous Q, avec la correction d'Itô.

Le modèle reçoit les nombres aléatoires de l'extérieur au lieu de les tirer lui-même. Ce choix permettra plus tard de réutiliser les mêmes tirages pour deux calculs, ce qui est indispensable pour les Greeks Monte-Carlo (chapitre 7).

### 3. `src/derivatives/methods/analytic.py`

- `d1_d2(option, model)` renvoie le couple (d₁, d₂).
- `price(option, model)` renvoie le prix Black-Scholes-Merton, call ou put.
- `greeks(option, model)` renvoie un dictionnaire avec les clés `price`, `delta`, `gamma`, `vega`, `theta`, `rho`, dans les mêmes unités que l'ancien code : vega pour une variation de σ de 1, theta par an, rho pour une variation de r de 1.

Contrainte : `analytic.py` ne doit pas importer l'ancien code. Tout se recode à partir des formules.

## Lancer les tests

```bash
PYTHONPATH=src python -m pytest tests/v2/test_session_01.py -q
```

Au départ, tous échouent avec `NotImplementedError`. La séance est terminée quand les 1 088 cas passent.

| Test | Ce qu'il vérifie |
|---|---|
| `test_call_payoff`, `test_put_payoff`, `test_unknown_kind_raises` | le payoff |
| `test_forward_and_discount` | les deux fonctions du modèle |
| `test_terminal_with_zero_shock_contains_ito_correction` | le −σ²/2 |
| `test_terminal_is_a_martingale_after_discounting` | E[e^{−rT} S_T] = S₀ e^{−qT}, sur 400 000 tirages |
| `test_reference_price` | call 10,4506 et put 5,5735 |
| `test_price_matches_legacy_code` | 432 combinaisons de paramètres, écart < 10⁻¹² |
| `test_put_call_parity` | parité sur 216 combinaisons |
| `test_greeks_match_legacy_code` | les 5 Greeks sur 432 combinaisons |
| `test_greeks_match_finite_differences` | les Greeks contre leur définition, indépendamment de l'ancien code |

## Pièges fréquents

- Oublier le −σ²/2 dans `terminal`. Deux tests le détectent.
- Le theta du put : le signe du terme en r K e^{−rT} change par rapport au call.
- Écrire le put en dupliquant le code du call au lieu d'utiliser N(−x) = 1 − N(x) : ça marche, mais c'est deux fois plus de code à maintenir.
- `price` doit renvoyer un `float`, pas un tableau numpy à zéro dimension.

## Quand tout passe

1. Commit : `git commit -m "Session 1: European option, GBM, closed-form price and Greeks"`.
2. Explique à l'oral, en 2 minutes et sans notes, pourquoi le test de martingale vérifie la correction d'Itô.
3. Séance 2 : l'arbre CRR, branché sur le même `EuropeanOption` et le même `GBM`.
