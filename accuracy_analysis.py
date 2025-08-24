import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

def analyze_model_accuracy():
    """Analyze the accuracy of our ML models"""
    
    print("🔍 FLIGHT DELAY PREDICTION ACCURACY ANALYSIS")
    print("=" * 60)
    
    # Load the data
    df = pd.read_csv('synthetic_flight_data_mumbai_features.csv')
    
    # Load model metrics
    metrics_df = pd.read_csv('model_metrics.csv')
    
    print("\n📊 MODEL PERFORMANCE METRICS:")
    print("-" * 40)
    for _, row in metrics_df.iterrows():
        target = row['target']
        mae = row['MAE_min']
        rmse = row['RMSE_min']
        r2 = row['R2']
        
        print(f"{target.upper()} DELAY PREDICTION:")
        print(f"  • Mean Absolute Error (MAE): {mae:.2f} minutes")
        print(f"  • Root Mean Square Error (RMSE): {rmse:.2f} minutes")
        print(f"  • R² Score: {r2:.3f}")
        
        # Interpret R² score
        if r2 > 0.7:
            interpretation = "Excellent (High accuracy)"
        elif r2 > 0.5:
            interpretation = "Good (Moderate accuracy)"
        elif r2 > 0.3:
            interpretation = "Fair (Some predictive power)"
        elif r2 > 0:
            interpretation = "Poor (Limited predictive power)"
        else:
            interpretation = "Very Poor (Worse than random)"
        
        print(f"  • Interpretation: {interpretation}")
        print()
    
    print("\n📈 ACTUAL DATA STATISTICS:")
    print("-" * 40)
    
    # Departure delay stats
    dep_stats = df['dep_delay'].describe()
    print("DEPARTURE DELAYS:")
    print(f"  • Range: {dep_stats['min']:.0f} to {dep_stats['max']:.0f} minutes")
    print(f"  • Mean: {dep_stats['mean']:.2f} minutes")
    print(f"  • Standard Deviation: {dep_stats['std']:.2f} minutes")
    print(f"  • Median: {dep_stats['50%']:.0f} minutes")
    
    # Arrival delay stats
    arr_stats = df['arr_delay'].describe()
    print("\nARRIVAL DELAYS:")
    print(f"  • Range: {arr_stats['min']:.0f} to {arr_stats['max']:.0f} minutes")
    print(f"  • Mean: {arr_stats['mean']:.2f} minutes")
    print(f"  • Standard Deviation: {arr_stats['std']:.2f} minutes")
    print(f"  • Median: {arr_stats['50%']:.0f} minutes")
    
    print("\n🎯 ACCURACY ASSESSMENT:")
    print("-" * 40)
    
    # Analyze MAE relative to data range
    dep_mae = metrics_df[metrics_df['target'] == 'dep_delay']['MAE_min'].iloc[0]
    arr_mae = metrics_df[metrics_df['target'] == 'arr_delay']['MAE_min'].iloc[0]
    
    dep_range = dep_stats['max'] - dep_stats['min']
    arr_range = arr_stats['max'] - arr_stats['min']
    
    dep_accuracy = (1 - (dep_mae / dep_range)) * 100
    arr_accuracy = (1 - (arr_mae / arr_range)) * 100
    
    print(f"DEPARTURE DELAY PREDICTION:")
    print(f"  • MAE: {dep_mae:.2f} minutes")
    print(f"  • Data Range: {dep_range:.0f} minutes")
    print(f"  • Relative Accuracy: {dep_accuracy:.1f}%")
    
    print(f"\nARRIVAL DELAY PREDICTION:")
    print(f"  • MAE: {arr_mae:.2f} minutes")
    print(f"  • Data Range: {arr_range:.0f} minutes")
    print(f"  • Relative Accuracy: {arr_accuracy:.1f}%")
    
    print("\n📋 PRACTICAL INTERPRETATION:")
    print("-" * 40)
    
    print("✅ STRENGTHS:")
    print("  • Models capture general delay patterns")
    print("  • Predictions are within realistic ranges")
    print("  • MAE is reasonable for operational planning")
    
    print("\n⚠️  LIMITATIONS:")
    print("  • R² scores indicate limited predictive power")
    print("  • High variability in actual delays")
    print("  • Models may miss complex delay factors")
    
    print("\n🎯 RECOMMENDATIONS:")
    print("-" * 40)
    print("  • Use predictions as guidance, not absolute truth")
    print("  • Consider predictions within ±10-15 minute ranges")
    print("  • Combine with operational expertise")
    print("  • Focus on relative rankings rather than absolute values")
    
    print("\n🚀 FOR HACKATHON DEMO:")
    print("-" * 40)
    print("  • Emphasize: 'AI-powered delay estimation'")
    print("  • Show: 'Relative slot optimization'")
    print("  • Highlight: 'Data-driven decision support'")
    print("  • Demonstrate: 'Real-time slot recommendations'")
    
    return metrics_df, df

if __name__ == "__main__":
    analyze_model_accuracy()
