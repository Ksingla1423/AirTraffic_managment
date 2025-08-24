import subprocess
import json
import sys
from datetime import datetime

def save_query_output(query, output_file="query_results.txt"):
    """Run a Gemini query and save the output to a file"""
    
    print(f"🔍 Running query: {query}")
    print(f"💾 Saving output to: {output_file}")
    
    try:
        # Run the Gemini query
        result = subprocess.run([
            "python", "gemini.py", "--query", query
        ], capture_output=True, text=True, check=True)
        
        # Parse the JSON output
        output_data = json.loads(result.stdout)
        
        # Format the output nicely
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        formatted_output = f"""
{'='*60}
FLIGHT QUERY RESULTS
{'='*60}
Timestamp: {timestamp}
Query: {query}

INTENT: {output_data.get('intent', 'N/A')}

ANSWER:
{output_data.get('answer', 'N/A')}

DETAILS:
{json.dumps(output_data.get('details', {}), indent=2, default=str)}

TABLE DATA:
{json.dumps(output_data.get('table', []), indent=2, default=str)}
{'='*60}
"""
        
        # Save to file
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(formatted_output)
        
        print(f"✅ Output saved to {output_file}")
        print(f"📊 Intent: {output_data.get('intent', 'N/A')}")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Error running query: {e}")
        print(f"Error output: {e.stderr}")
        return False
    except json.JSONDecodeError as e:
        print(f"❌ Error parsing JSON output: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def main():
    if len(sys.argv) < 2:
        print("Usage: python save_output.py 'your query here'")
        print("Example: python save_output.py 'Best slot for IndiGo tomorrow 9 am?'")
        return
    
    query = sys.argv[1]
    output_file = f"query_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    
    success = save_query_output(query, output_file)
    
    if success:
        print(f"\n🎉 Query completed successfully!")
        print(f"📁 Check the results in: {output_file}")
        
        # Show a preview of the saved file
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                content = f.read()
                print(f"\n📋 PREVIEW OF SAVED OUTPUT:")
                print("-" * 40)
                print(content[:500] + "..." if len(content) > 500 else content)
        except Exception as e:
            print(f"Could not preview file: {e}")

if __name__ == "__main__":
    main()
