import pandas as pd
import numpy as np
import random

material_cost_ranges = {
    'Terracotta': (50, 150), 'Clay': (50, 150), 'Wood': (100, 300),
    'Wool': (100, 300), 'Fabric': (100, 300), 'Silver': (200, 500),
    'Brass': (200, 500), 'Leather': (250, 450),
}

def generate_best_data(num_records=1000): # Let's increase the number of records for better training
    artisan_ids = [f'artisan_{i}' for i in range(1, 21)]
    product_categories = ['Terracotta Lamp', 'Wooden Sculpture', 'Hand-woven Rug', 'Pottery', 'Clay Vase',
                          'Silver Jewelry', 'Leather Bag', 'Embroidery Artwork', 'Brass Idol', 'Block Print Fabric',
                          'Ceramic Mug', 'Glass Painting', 'Hand-painted Saree', 'Jute Bag', 'Stone Carving']
    materials = ['Terracotta', 'Wood', 'Wool', 'Clay', 'Ceramic', 'Silver', 'Leather', 'Cotton', 'Brass', 'Fabric', 'Glass', 'Stone', 'Jute']

    data = []
    artisan_experience = {artisan_id: random.uniform(1.0, 5.0) for artisan_id in artisan_ids}

    for _ in range(num_records):
        artisan_id = random.choice(artisan_ids)
        category = random.choice(product_categories)
        material = random.choice(materials)

        demand_index = round(random.uniform(1.0, 10.0), 2)

        cost_range = material_cost_ranges.get(material, (50, 250))
        material_cost = round(random.uniform(cost_range[0], cost_range[1]), 2)

        artisan_level = artisan_experience[artisan_id]
        base_price = (material_cost * random.uniform(2.0, 5.0)) * (1 + demand_index/10) * (1 + artisan_level/10)
        price = round(base_price, 2)

        commission_rate = round(random.uniform(0.10, 0.20), 2)

        data.append({
            'artisan_id': artisan_id,
            'product_category': category,
            'material': material,
            'sale_price': price,
            'platform_commission_rate': commission_rate,
            'demand_index': demand_index,
            'material_cost': material_cost,
            'artisan_experience_level': artisan_level
        })

    df = pd.DataFrame(data)

    # --- NEW: Feature Engineering ---
    df['demand_to_cost_ratio'] = df['demand_index'] / df['material_cost']

    # Calculate average price per category and merge it back
    category_avg_prices = df.groupby('product_category')['sale_price'].mean().rename('category_avg_price')
    df = df.merge(category_avg_prices, on='product_category', how='left')

    df['commission_amount'] = df['sale_price'] * df['platform_commission_rate']
    df['net_earnings'] = df['sale_price'] - df['commission_amount']

    df.to_csv('best_sales_data.csv', index=False)
    print(f"Best dummy sales data with {len(df)} records generated and saved to best_sales_data.csv")

if __name__ == '__main__':
    generate_best_data()

