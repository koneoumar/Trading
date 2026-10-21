# Portfolio Quant Lab

Projet Python / Jupyter en deux volets :

1. **`01_suivi_portefeuille.ipynb`** — outil de suivi de portefeuille : valorisation, **P&L** (journalier, cumulé, réalisé / latent, par position, par mois), **performance** (CAGR, volatilité, **ratio de Sharpe**, Sortino, **drawdown maximal**, Calmar, VaR / CVaR), **alpha / bêta** vs S&P 500, contributions au risque, **stress tests** (scénarios historiques, chocs de marché, scénarios sur mesure).
2. **`02_backtest_strategies.ipynb`** — backtest de **5 stratégies systématiques** sur le S&P 500 (SPY et ses 9 ETF sectoriels), avec coûts de transaction, alpha, sous-périodes, épisodes de crise, robustesse des paramètres et diversification entre stratégies.

## Installation et lancement

```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks/
```

Les notebooks téléchargent les prix sur Yahoo Finance (`yfinance`, prix ajustés = rendements totaux) et les mettent en cache dans `data/cache/`.
Si Yahoo est inaccessible, `SOURCE = "auto"` bascule sur des **données synthétiques** avec un bandeau d'avertissement : elles ne servent qu'à tester le code, **jamais à tirer une conclusion financière**. Mettez `SOURCE = "yfinance"` pour obtenir une erreur plutôt qu'un repli silencieux.

## Utiliser votre propre portefeuille

Éditez (ou remplacez) `data/transactions_exemple.csv` :

| colonne | sens |
|---|---|
| `date` | date de l'opération (jour non coté → jour de bourse suivant) |
| `ticker` | symbole Yahoo ; `CASH` pour un dépôt (+) ou retrait (−) |
| `quantity` | > 0 achat, < 0 vente (pour `CASH` : le montant) |
| `price` | prix d'exécution ; **vide = cours de clôture du jour** |
| `fees` | frais (optionnel) |

Contraintes vérifiées : pas de vente à découvert, pas de cash négatif (ajoutez un dépôt `CASH` avant d'acheter).
Le portefeuille d'exemple (8 titres, 2 dépôts, 2 ventes) est fictif.

## Les 5 stratégies

| Stratégie | Univers | Règle |
|---|---|---|
| Tendance SMA 50/200 | SPY | investi si SMA 50 > SMA 200, sinon cash |
| Momentum sectoriel 12-1 | 9 ETF sectoriels | top 3 sur le rendement 12 mois hors dernier mois, mensuel |
| Retour à la moyenne RSI(2) | SPY | achat si RSI(2) < 10 et cours > SMA 200 ; sortie si RSI(2) > 60 |
| Volatilité cible 10 % | SPY | exposition = 10 % / vol EWMA, plafond 1,5×, hebdomadaire |
| Faible volatilité sectorielle | 9 ETF sectoriels | 3 secteurs les moins volatils sur 6 mois, mensuel |

**Protocole de backtest** : signal à la clôture de *t*, appliqué au rendement de *t+1* (pas de look-ahead) ; coût = 5 pb × turnover ; cash rémunéré au taux sans risque ; levier financé à taux sans risque + 0,5 % ; statistiques sur une fenêtre commune après un an de warm-up.

## Structure

```
quantlab/
  data.py        prix Yahoo + cache + repli synthétique
  metrics.py     Sharpe, Sortino, drawdown, Calmar, VaR/CVaR, alpha/bêta, tracking error, ...
  portfolio.py   transactions -> positions, valorisation, P&L, contributions au risque
  stress.py      scénarios historiques, chocs de marché (bêtas), scénarios sur mesure
  strategies.py  les 5 stratégies (poids cibles)
  backtest.py    moteur vectorisé, coûts, comparaison, sous-périodes, balayage de paramètres
  plots.py       graphiques matplotlib
notebooks/       les deux notebooks
data/            transactions d'exemple, cache des prix (ignoré par git)
tests/           tests pytest (métriques, P&L, absence de look-ahead, coûts, stratégies)
```

Tests : `pytest -q`

## Conventions et limites

- **Sharpe** : rendements excédentaires journaliers (taux sans risque constant `RF`, 2 % par défaut), annualisé en ×√252.
- **Alpha** : alpha de Jensen annualisé (régression CAPM journalière) avec t-stat ; à lire avec prudence.
- **Rendement du portefeuille** : TWR, dépôts et retraits neutralisés. P&L : coût de revient moyen pondéré, frais inclus.
- **Stress tests historiques** : poids actuels rejoués sur les fenêtres pic → creux du S&P 500 (dates approximatives, modifiables dans `quantlab/stress.py`) ; les titres non cotés à l'époque sont ignorés (colonne *Couverture*). Les chocs de marché sont une approximation linéaire par le bêta.
- **Backtest** : un seul historique, biais d'univers (ETF actuels), coûts simplifiés, pas de fiscalité. Un bon backtest ne garantit rien : voir la section « Limites » du notebook 2.

Ce projet est un outil d'analyse, pas un conseil en investissement.
