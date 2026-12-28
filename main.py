"""
Example: match the sample Soccerway and Transfermarkt datasets.

Run from the repository root after installing the package (pip install -e .):

    python main.py
"""

import pandas as pd

from players_matcher import BidirectionalPlayerMatcher, ProviderConfig


if __name__ == "__main__":
    # Configure providers
    soccerway_config = ProviderConfig(
        name='soccerway',
        player_name_col='player_name',
        player_id_col='player_id',
        date_of_birth_col='date_of_birth'
    )

    transfermarkt_config = ProviderConfig(
        name='transfermarkt',
        player_name_col='player_name',
        player_id_col='player_id',
        date_of_birth_col='date_of_birth'
    )

    # Load datasets
    soccerway_df = pd.read_csv('data/soccerway_dataset.csv', dtype={"player_id": str})
    transfermarkt_df = pd.read_csv('data/transfermarkt_dataset.csv', dtype={"player_id": str})

    # Initialize matcher
    matcher = BidirectionalPlayerMatcher(
        provider_a=soccerway_config,
        provider_b=transfermarkt_config,
        min_similarity=0.5,
        ngram_size=3
    )

    # Perform matching
    matched_players = matcher.match_datasets(
        df_a=soccerway_df,
        df_b=transfermarkt_df,
        output_file='results/matched_players.csv',
        verbose=True
    )

    print("\nSample matches:")
    print(matched_players.head())
