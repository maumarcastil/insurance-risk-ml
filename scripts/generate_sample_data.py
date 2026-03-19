#!/usr/bin/env python3
"""
Generate synthetic insurance data for testing.

Madurito - Insurance Risk ML
"""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


def generate_auto_risk_data(n_policies: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic auto insurance policy data."""
    np.random.seed(seed)

    # Dates
    start_date = datetime(2022, 1, 1)
    end_date = datetime(2024, 6, 30)

    # Entities
    policy_id = np.arange(1, n_policies + 1)
    driver_id = np.random.randint(1000, 9999, n_policies)

    # Policy dates
    effective_dates = np.random.choice(
        pd.date_range(start_date, end_date, freq='D'),
        n_policies
    )

    # Demographics
    driver_age = np.random.randint(16, 80, n_policies)
    years_of_licence = np.clip(driver_age - 16 - np.random.randint(0, 5, n_policies), 0, 60)

    # Vehicle
    vehicle_year = np.random.randint(1995, 2024, n_policies)
    vehicle_age = 2024 - vehicle_year
    vehicle_value = np.random.exponential(scale=20000, size=n_policies).clip(1000, 150000)
    vehicle_makes = ['Toyota', 'Honda', 'Ford', 'Chevrolet', 'Nissan', 'BMW', 'Mercedes', 'Audi']
    vehicle_make = np.random.choice(vehicle_makes, n_policies, p=[0.18, 0.16, 0.15, 0.14, 0.12, 0.08, 0.08, 0.09])

    # Policy details
    coverage_deductible = np.random.choice([250, 500, 1000, 2000], n_policies, p=[0.3, 0.4, 0.2, 0.1])
    premium_amount = np.random.lognormal(mean=9, sigma=0.8, size=n_policies).clip(500, 8000)
    # Correlation: higher value -> higher premium
    premium_amount = premium_amount * (vehicle_value / vehicle_value.mean()) * np.random.uniform(0.8, 1.2, n_policies)

    # Historical behavior (synthetic with correlation to risk)
    # Younger drivers, higher vehicle value, higher frequency
    base_freq = 0.05  # 5% annual claim rate
    age_factor = np.clip((50 - driver_age) / 50, 0, 1)  # younger = higher risk
    vehicle_age_factor = np.clip(1 - (vehicle_age / 20), 0, 1)  # newer = higher risk
    value_factor = np.log1p(vehicle_value) / 10  # expensive = higher risk

    historical_claim_frequency_24m = base_freq * (
        1 + 2 * age_factor + 0.5 * vehicle_age_factor + 0.3 * value_factor
    ) * np.random.uniform(0.5, 1.5, n_policies)
    historical_claim_frequency_24m = np.clip(historical_claim_frequency_24m, 0, 3)

    # Severity (dollars per claim)
    historical_claim_severity_avg_24m = np.random.lognormal(8, 0.6, n_policies) * (
        1 + 0.5 * (vehicle_value / 50000)
    )
    historical_claim_severity_avg_24m = np.clip(historical_claim_severity_avg_24m, 1000, 50000)

    # Payment behavior
    payment_delay_avg_6m = np.random.exponential(scale=2, size=n_policies) * age_factor
    payment_delay_avg_6m = np.clip(payment_delay_avg_6m, 0, 15)

    # External scores (synthetic)
    credit_bureau_score = np.random.normal(650, 80, n_policies).clip(300, 850)
    # Correlated: good credit = lower claims
    credit_bureau_score += (0.5 - historical_claim_frequency_24m) * 50
    credit_bureau_score = credit_bureau_score.clip(300, 850)

    telematics_risk_score = np.random.beta(2, 5, n_policies) * 100  # 0-100, skewed low
    telematics_risk_score += age_factor * 30
    telematics_risk_score = telematics_risk_score.clip(0, 100)

    # Location risk (synth)
    postal_code_risk_zone = np.random.choice(['A', 'B', 'C', 'D'], n_policies, p=[0.4, 0.3, 0.2, 0.1])

    # Target: claim occurred in next 12 months (synthetic ground truth)
    # Use logistic model on risk drivers to generate realistic target
    logit = (
        -3.0  # base rate ~5% annual
        + 1.5 * np.log1p(historical_claim_frequency_24m)
        + 0.8 * np.log1p(historical_claim_severity_avg_24m / 5000)
        + 2.0 * age_factor
        + 1.0 * vehicle_age_factor
        + 0.5 * (payment_delay_avg_6m / 10)
        - 0.3 * (credit_bureau_score - 600) / 100
        + 0.4 * (telematics_risk_score / 100)
    )
    prob_claim = 1 / (1 + np.exp(-logit))
    claim_occurred = np.random.binomial(1, prob_claim)

    # Build DataFrame
    df = pd.DataFrame({
        'policy_id': policy_id,
        'driver_id': driver_id,
        'snapshot_date': effective_dates,
        'product_type': 'auto',
        'driver_age': driver_age,
        'years_of_licence': years_of_licence,
        'vehicle_year': vehicle_year,
        'vehicle_age': vehicle_age,
        'vehicle_make': vehicle_make,
        'vehicle_value': vehicle_value,
        'coverage_deductible': coverage_deductible,
        'premium_amount': premium_amount,
        'historical_claim_frequency_24m': np.round(historical_claim_frequency_24m, 3),
        'historical_claim_severity_avg_24m': np.round(historical_claim_severity_avg_24m, 1),
        'payment_delay_avg_6m': np.round(payment_delay_avg_6m, 1),
        'credit_bureau_score': np.round(credit_bureau_score, 0).astype(int),
        'telematics_risk_score': np.round(telematics_risk_score, 1),
        'postal_code_risk_zone': postal_code_risk_zone,
        'exposure_weight': 1.0,
        'claim_occurred': claim_occurred,
    })

    # Derived columns
    df['coverage_deductible_ratio'] = df['coverage_deductible'] / df['vehicle_value'].clip(lower=1)
    df['exp_ratio'] = df['premium_amount'] / df['vehicle_value'].clip(lower=1)
    df['driver_age_group'] = pd.cut(
        df['driver_age'],
        bins=[0, 20, 25, 35, 50, 100],
        labels=['<20', '20-25', '25-35', '35-50', '50+']
    )

    return df


def generate_vida_risk_data(n_policies: int = 5000, seed: int = 43) -> pd.DataFrame:
    """Generate synthetic life insurance data."""
    np.random.seed(seed)

    policy_id = np.arange(1, n_policies + 1)
    effective_dates = np.random.choice(
        pd.date_range('2022-01-01', '2024-06-30', freq='D'),
        n_policies
    )

    age = np.random.randint(18, 80, n_policies)
    gender = np.random.choice(['M', 'F'], n_policies, p=[0.52, 0.48])
    smoker = np.random.choice([0, 1], n_policies, p=[0.8, 0.2])
    bmi = np.random.normal(27, 4, n_policies).clip(15, 45)

    # Annual premium (life insurance is usually level premium)
    sum_assured = np.random.lognormal(10, 0.7, n_policies).clip(50000, 2000000)
    premium = sum_assured * np.random.uniform(0.005, 0.03, n_policies)

    # External mortality score
    mortality_score = np.random.beta(2, 10, n_policies) * 1000
    mortality_score += (age - 40) * 10
    mortality_score += smoker * 300
    mortality_score += (bmi - 25) * 5
    mortality_score = np.clip(mortality_score, 50, 1200)

    # Target: death in next 12 months (very rare)
    logit = (
        -7.0
        + 0.1 * (age - 40)
        + 0.3 * smoker
        + 0.2 * (bmi - 25)
        + mortality_score * 0.002
    )
    prob_death = 1 / (1 + np.exp(-logit))
    death_occurred = np.random.binomial(1, prob_death)

    df = pd.DataFrame({
        'policy_id': policy_id,
        'snapshot_date': effective_dates,
        'product_type': 'vida',
        'age': age,
        'gender': gender,
        'smoker': smoker,
        'bmi': np.round(bmi, 1),
        'sum_assured': np.round(sum_assured, -3).astype(int),
        'annual_premium': np.round(premium, -2).astype(int),
        'mortality_score': np.round(mortality_score, 1),
        'exposure_weight': 1.0,
        'death_occurred': death_occurred,
    })

    return df


def main():
    output_dir = Path('data/raw')
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating auto risk dataset...")
    auto_df = generate_auto_risk_data(n_policies=20000)
    auto_path = output_dir / 'auto_risk_sample.csv'
    auto_df.to_csv(auto_path, index=False)
    print(f"Saved {len(auto_df)} auto policies to {auto_path}")

    print("Generating vida risk dataset...")
    vida_df = generate_vida_risk_data(n_policies=10000)
    vida_path = output_dir / 'vida_risk_sample.csv'
    vida_df.to_csv(vida_path, index=False)
    print(f"Saved {len(vida_df)} vida policies to {vida_path}")

    print("\nDataset stats:")
    print(f"Auto claim rate: {auto_df['claim_occurred'].mean():.4%}")
    print(f"Vida death rate: {vida_df['death_occurred'].mean():.4%}")

    print("\n✅ Data generation complete!")


if __name__ == "__main__":
    main()
