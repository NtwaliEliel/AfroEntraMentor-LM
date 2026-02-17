"""
Dataset Generator for AfriMentor-LM
Generates diverse instruction-response pairs for African entrepreneurship mentorship
"""

import json
import random

# Base dataset with 20 curated examples (already created)
# This script will generate additional 1,980 examples programmatically

# Topic categories
TOPICS = {
    "startup_validation": [
        "How do I validate my {product_type} idea in {country}?",
        "What's the best way to test market demand for {product_type} in {city}?",
        "How can I run customer discovery interviews in {country} with no budget?",
        "What are signs that my {product_type} idea won't work in {market}?",
    ],
    "business_models": [
        "What business model works best for {industry} startups in {country}?",
        "Should I use a subscription or one-time payment model for {product_type}?",
        "How do I choose between B2B and B2C for my {industry} startup?",
        "What are the pros and cons of marketplace vs direct sales in {country}?",
    ],
    "bootstrapping": [
        "How can I start a {industry} business with less than {amount}?",
        "What are creative ways to bootstrap a {product_type} startup in {country}?",
        "Should I keep my job while building my startup in {city}?",
        "How do I generate initial revenue to fund my {industry} business?",
    ],
    "financial_literacy": [
        "How do I manage cash flow for my {industry} business?",
        "What financial metrics should I track for my {product_type} startup?",
        "How do I separate personal and business finances in {country}?",
        "What's the difference between profit and cash flow?",
    ],
    "scaling": [
        "How do I scale from {small_number} to {large_number} customers in {country}?",
        "When should I hire my first employee for my {industry} startup?",
        "How can I expand my business from {city1} to {city2}?",
        "What systems do I need before scaling my {product_type} business?",
    ],
    "monetization": [
        "How should I price my {product_type} in {country}?",
        "What are effective pricing strategies for {market} markets?",
        "Should I offer discounts or maintain premium pricing for {product_type}?",
        "How do I increase average order value for my {industry} business?",
    ],
    "marketing": [
        "How can I market my {product_type} on social media in {country}?",
        "What's the best marketing channel for {industry} startups in {city}?",
        "How do I build a brand for my {product_type} business with no budget?",
        "What content should I create to attract customers in {market}?",
    ],
    "team_building": [
        "How do I find a technical co-founder in {country}?",
        "What should I look for when hiring my first employee?",
        "How do I motivate a team when I can't pay high salaries?",
        "Should I hire full-time or use freelancers for my {industry} startup?",
    ],
    "funding": [
        "How can I raise funding for my startup in {country}?",
        "What do investors look for in {industry} startups?",
        "Should I bootstrap or seek investment for my {product_type} business?",
        "How do I prepare a pitch deck for African investors?",
    ],
    "legal_compliance": [
        "What legal documents do I need to start a business in {country}?",
        "How do I register my {industry} business in {city}?",
        "What tax obligations do small businesses have in {country}?",
        "Do I need a lawyer to start a business in {country}?",
    ],
}

# Variables for template filling
COUNTRIES = ["Nigeria", "Kenya", "Ghana", "South Africa", "Rwanda", "Uganda", "Tanzania", "Ethiopia", "Senegal", "Côte d'Ivoire"]
CITIES = {
    "Nigeria": ["Lagos", "Abuja", "Port Harcourt", "Kano"],
    "Kenya": ["Nairobi", "Mombasa", "Kisumu", "Nakuru"],
    "Ghana": ["Accra", "Kumasi", "Takoradi", "Tamale"],
    "South Africa": ["Johannesburg", "Cape Town", "Durban", "Pretoria"],
    "Rwanda": ["Kigali", "Butare", "Gisenyi"],
    "Uganda": ["Kampala", "Entebbe", "Gulu"],
    "Tanzania": ["Dar es Salaam", "Arusha", "Mwanza"],
    "Ethiopia": ["Addis Ababa", "Dire Dawa", "Mekelle"],
    "Senegal": ["Dakar", "Thiès", "Saint-Louis"],
    "Côte d'Ivoire": ["Abidjan", "Bouaké", "Yamoussoukro"],
}

INDUSTRIES = ["fintech", "agritech", "e-commerce", "edtech", "healthtech", "logistics", "food delivery", "SaaS", "mobile apps", "consulting"]
PRODUCT_TYPES = ["mobile app", "web platform", "physical product", "service", "subscription box", "marketplace", "SaaS tool", "consulting service"]
MARKETS = ["low-income", "middle-class", "youth", "women", "rural", "urban", "SME", "enterprise"]
AMOUNTS = ["$500", "$1,000", "$2,000", "$5,000", "₦100,000", "KSh 50,000", "GH₵2,000", "R10,000"]

def generate_instruction(template, country=None):
    """Generate an instruction from a template"""
    if country is None:
        country = random.choice(COUNTRIES)
    
    city = random.choice(CITIES.get(country, ["the capital"]))
    city1, city2 = random.sample(CITIES.get(country, ["City A", "City B"]), 2) if len(CITIES.get(country, [])) >= 2 else ["City A", "City B"]
    
    return template.format(
        country=country,
        city=city,
        city1=city1,
        city2=city2,
        industry=random.choice(INDUSTRIES),
        product_type=random.choice(PRODUCT_TYPES),
        market=random.choice(MARKETS),
        amount=random.choice(AMOUNTS),
        small_number=random.choice(["10", "20", "50"]),
        large_number=random.choice(["100", "200", "500", "1000"]),
    )

def generate_response(instruction, topic):
    """Generate a contextual response based on the instruction and topic"""
    # This is a simplified response generator
    # In practice, you'd want more sophisticated response generation
    
    responses = {
        "startup_validation": [
            "Start by conducting customer interviews with at least 20-30 potential users. Create a simple landing page to test interest, and consider running a small pilot program. Focus on understanding the specific pain points in your target market.",
            "Begin with market research in your local area. Use social media polls, community forums, and direct conversations. Build a minimum viable product (MVP) and test it with early adopters. Track metrics like sign-up rates and engagement.",
            "Validation requires both qualitative and quantitative data. Interview potential customers, analyze competitor offerings, and run small-scale tests. Look for willingness to pay, not just interest. Pre-sales are the strongest validation signal.",
        ],
        "business_models": [
            "Consider your target market's ability to pay and preferences. Subscription models work well for recurring value, while one-time payments suit products with clear immediate value. Test both with small customer groups if possible.",
            "The best model depends on your unit economics and customer behavior. Analyze your costs, customer acquisition expenses, and lifetime value. In African markets, mobile money integration is crucial for any model.",
            "Evaluate multiple revenue streams. Many successful African startups use hybrid models combining subscriptions, transaction fees, and premium features. Start simple and iterate based on customer feedback.",
        ],
        "bootstrapping": [
            "Focus on generating revenue from day one. Offer services before building products, pre-sell to early customers, and keep operational costs minimal. Use free tools and leverage partnerships instead of hiring.",
            "Start with what you have. Provide consulting or freelance services in your domain to fund product development. Reinvest all profits and maintain a lean operation. Many successful entrepreneurs bootstrapped while keeping their day jobs initially.",
            "Bootstrapping requires discipline. Separate personal and business finances, track every expense, and prioritize revenue-generating activities. Build incrementally rather than trying to launch a perfect product.",
        ],
        "financial_literacy": [
            "Track your cash flow weekly using simple spreadsheets or free accounting software. Understand the difference between profit (revenue minus costs) and cash flow (actual money in your account). Many profitable businesses fail due to poor cash management.",
            "Essential metrics include revenue, gross margin, customer acquisition cost (CAC), lifetime value (LTV), and burn rate. Aim for LTV to be at least 3x your CAC. Monitor these monthly and adjust your strategy accordingly.",
            "Open a separate business bank account immediately. Use accounting software like Wave (free) or QuickBooks. Record every transaction, save receipts, and reconcile accounts monthly. This discipline prevents costly mistakes.",
        ],
        "scaling": [
            "Scaling requires systems and processes. Document your operations, automate where possible, and build a team gradually. Focus on customer retention (cheaper than acquisition) and ensure your unit economics work before scaling.",
            "Before scaling, validate that your business model is profitable at the current level. Hire strategically, starting with part-time or contract workers. Invest in technology to handle increased volume without proportional cost increases.",
            "Growth should be sustainable. Track key metrics like customer acquisition cost, churn rate, and profit margins. Scale marketing channels that have proven ROI. Build infrastructure (systems, team, technology) before pursuing aggressive growth.",
        ],
        "monetization": [
            "Pricing should reflect the value you provide, not just your costs. Research competitor pricing, understand your target market's willingness to pay, and test different price points. In African markets, consider mobile money transaction limits and customer payment patterns.",
            "Use tiered pricing to capture different customer segments. Offer a basic tier for price-sensitive customers and premium tiers with additional features. Psychological pricing (e.g., $99 vs $100) can improve conversion rates.",
            "Calculate your full costs including hidden expenses, then add appropriate margin (typically 30-50% for products, higher for services). Consider value-based pricing for unique offerings. Test pricing with small customer groups before full launch.",
        ],
        "marketing": [
            "Focus on platforms where your target customers spend time. For most African markets, this means Facebook, Instagram, WhatsApp, and increasingly TikTok. Create valuable content consistently, engage with your audience, and use targeted paid advertising strategically.",
            "Content marketing works well with limited budgets. Share educational content, customer success stories, and behind-the-scenes insights. Use local languages and cultural references. Partner with micro-influencers who have engaged audiences in your niche.",
            "Start with organic social media to build an audience. Post consistently (daily on Instagram/Facebook), engage with followers, and create shareable content. Once you have traction, invest in paid ads targeting specific demographics and locations.",
        ],
        "team_building": [
            "Look for co-founders in startup communities, tech hubs, and university entrepreneurship programs. Attend networking events and be clear about your vision and what you're looking for. Complementary skills are more important than similar backgrounds.",
            "Your first hire should fill your biggest gap. If you're technical, consider a business/sales person. If you're business-focused, hire a technical person. Look for cultural fit, self-motivation, and willingness to work in startup uncertainty.",
            "When cash is limited, offer equity, flexible work arrangements, and growth opportunities. Build a strong culture and mission that people want to be part of. Many talented people will accept lower salaries for the right opportunity and learning experience.",
        ],
        "funding": [
            "Start by bootstrapping to prove traction. Once you have revenue or strong user growth, explore angel investors, accelerators, and grant programs. In Africa, look at programs from Mastercard Foundation, African Development Bank, and local innovation hubs.",
            "Investors want to see traction, a strong team, and a large addressable market. Prepare a solid pitch deck covering problem, solution, market size, business model, traction, team, and funding ask. Practice your pitch extensively.",
            "Consider whether you actually need external funding. Bootstrapping maintains control and forces discipline. If you do raise, choose investors who bring more than money—look for industry expertise, networks, and genuine interest in your success.",
        ],
        "legal_compliance": [
            "Start with basic business registration at your country's registrar of companies. You'll need a business name, registered address, and identification documents. Costs vary but typically range from $50-$500 depending on business structure.",
            "Essential legal steps include business registration, tax registration, and obtaining necessary licenses for your industry. Consult with a local lawyer for specific requirements. Many countries have online portals that simplify registration.",
            "While you can handle basic registration yourself, consult a lawyer for contracts, partnership agreements, and industry-specific compliance. Budget $500-$2,000 for initial legal setup. Proper legal foundation prevents costly problems later.",
        ],
    }
    
    return random.choice(responses.get(topic, ["This requires careful consideration of your specific context and market conditions. Research best practices, consult with mentors, and test different approaches to find what works for your situation."]))

def main():
    # Load existing curated examples
    with open('entrepreneurship_qa.json', 'r') as f:
        dataset = json.load(f)
    
    print(f"Loaded {len(dataset)} curated examples")
    
    # Generate additional examples to reach 2000 total
    target_size = 2000
    examples_to_generate = target_size - len(dataset)
    
    print(f"Generating {examples_to_generate} additional examples...")
    
    for i in range(examples_to_generate):
        topic = random.choice(list(TOPICS.keys()))
        template = random.choice(TOPICS[topic])
        instruction = generate_instruction(template)
        response = generate_response(instruction, topic)
        
        dataset.append({
            "instruction": instruction,
            "response": response
        })
        
        if (i + 1) % 200 == 0:
            print(f"Generated {i + 1}/{examples_to_generate} examples")
    
    # Shuffle dataset
    random.shuffle(dataset)
    
    # Save full dataset
    with open('entrepreneurship_qa_full.json', 'w') as f:
        json.dump(dataset, f, indent=2)
    
    print(f"\nDataset generation complete!")
    print(f"Total examples: {len(dataset)}")
    print(f"Saved to: entrepreneurship_qa_full.json")
    
    # Create train/val split
    split_idx = int(len(dataset) * 0.9)
    train_data = dataset[:split_idx]
    val_data = dataset[split_idx:]
    
    with open('train_data.json', 'w') as f:
        json.dump(train_data, f, indent=2)
    
    with open('val_data.json', 'w') as f:
        json.dump(val_data, f, indent=2)
    
    print(f"\nTrain examples: {len(train_data)}")
    print(f"Validation examples: {len(val_data)}")
    print(f"Split ratio: {len(train_data)/len(dataset):.1%} train, {len(val_data)/len(dataset):.1%} validation")

if __name__ == "__main__":
    random.seed(42)  # For reproducibility
    main()
