"""
Legal Document Analyzer
Analyzes legal documents and provides structured insights including:
- Executive Summary
- Key Points Extraction
- Ambiguous Language Identification
- Risk Assessment
- Obligations/Requirements Extraction
- Entity Extraction (parties, dates, amounts)
"""

import sys
from pathlib import Path
from llama_cpp import Llama
from config import (
    MODEL_PATH, 
    check_model_exists,
    LEGAL_CONTEXT_SIZE,
    MAX_DOCUMENT_SIZE,
    LEGAL_ANALYSIS_PARAMS
)


def get_document_input():
    """
    Interactive input handler - prompts user for file path or paste text
    
    Returns:
        str: Document text content
    """
    print("\n" + "="*70)
    print("  Legal Document Analyzer")
    print("="*70)
    print("\nHow would you like to provide the document?")
    print("1. File path")
    print("2. Paste text directly")
    
    while True:
        choice = input("\nEnter choice (1 or 2): ").strip()
        
        if choice == "1":
            file_path = input("\nEnter file path: ").strip()
            # Remove quotes if user pasted path with quotes
            file_path = file_path.strip('"').strip("'")
            
            try:
                path = Path(file_path)
                if not path.exists():
                    print(f"❌ Error: File not found at '{file_path}'")
                    continue
                
                # Try different encodings
                encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']
                for encoding in encodings:
                    try:
                        with open(path, 'r', encoding=encoding) as f:
                            content = f.read()
                        print(f"✅ File loaded successfully (encoding: {encoding})")
                        return content.strip()
                    except UnicodeDecodeError:
                        continue
                
                print("❌ Error: Could not decode file. Please ensure it's a text file.")
                continue
                
            except Exception as e:
                print(f"❌ Error reading file: {e}")
                continue
                
        elif choice == "2":
            print("\nPaste your document text (press Enter, then Ctrl+D (Mac/Linux) or Ctrl+Z (Windows) when done):")
            print("(Or type 'END' on a new line to finish)")
            
            lines = []
            try:
                while True:
                    line = input()
                    if line.strip() == "END":
                        break
                    lines.append(line)
            except EOFError:
                pass
            
            content = "\n".join(lines)
            if not content.strip():
                print("❌ Error: No text provided")
                continue
            
            print(f"✅ Text received ({len(content)} characters)")
            return content.strip()
        else:
            print("❌ Invalid choice. Please enter 1 or 2.")


def chunk_document(text, llm, max_tokens=MAX_DOCUMENT_SIZE):
    """
    Split document into chunks if it exceeds context window
    
    Args:
        text: Document text
        llm: Llama model instance for tokenization
        max_tokens: Maximum tokens per chunk
    
    Returns:
        list: List of text chunks
    """
    # Tokenize the document
    tokens = llm.tokenize(text.encode('utf-8'))
    
    if len(tokens) <= max_tokens:
        return [text]
    
    # Need to chunk
    print(f"\n⚠️  Document is large ({len(tokens)} tokens). Splitting into chunks...")
    
    chunks = []
    chunk_tokens = []
    current_chunk = []
    
    # Split by sentences first (rough approximation)
    sentences = text.split('. ')
    
    for sentence in sentences:
        sentence_tokens = llm.tokenize(sentence.encode('utf-8'))
        
        if len(chunk_tokens) + len(sentence_tokens) > max_tokens:
            # Save current chunk
            chunks.append('. '.join(current_chunk) + '.')
            current_chunk = [sentence]
            chunk_tokens = sentence_tokens
        else:
            current_chunk.append(sentence)
            chunk_tokens.extend(sentence_tokens)
    
    # Add final chunk
    if current_chunk:
        chunks.append('. '.join(current_chunk))
    
    print(f"   Split into {len(chunks)} chunks")
    return chunks


def analyze_section(llm, document_text, analysis_type, system_prompt):
    """
    Perform a single analysis pass on the document
    
    Args:
        llm: Llama model instance
        document_text: Document text to analyze
        analysis_type: Name of analysis type (for display)
        system_prompt: System prompt for this analysis
    
    Returns:
        str: Analysis result
    """
    print(f"\n{'='*70}")
    print(f"  {analysis_type}")
    print('='*70)
    print("Analyzing... ", end="", flush=True)
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Analyze the following legal document:\n\n{document_text}"}
    ]
    
    response = llm.create_chat_completion(
        messages=messages,
        stream=True,
        **LEGAL_ANALYSIS_PARAMS
    )
    
    # Stream and collect response
    result = ""
    print("\n")  # New line after "Analyzing..."
    for chunk in response:
        delta = chunk['choices'][0]['delta']
        if 'content' in delta:
            content = delta['content']
            print(content, end="", flush=True)
            result += content
    
    print("\n")  # New line after response
    return result


def format_output(analyses):
    """
    Format all analyses into structured output
    
    Args:
        analyses: Dictionary of analysis type -> result
    """
    print("\n" + "="*70)
    print("  COMPLETE ANALYSIS REPORT")
    print("="*70)
    
    for analysis_type, result in analyses.items():
        print(f"\n{'='*70}")
        print(f"  {analysis_type.upper()}")
        print('='*70)
        print(result)


def save_output(analyses, output_path=None):
    """
    Save analysis results to file
    
    Args:
        analyses: Dictionary of analysis type -> result
        output_path: Optional file path to save to
    """
    if output_path is None:
        save = input("\n💾 Save analysis to file? (y/n): ").strip().lower()
        if save != 'y':
            return
        
        output_path = input("Enter output file path (or press Enter for 'legal_analysis_output.txt'): ").strip()
        if not output_path:
            output_path = "legal_analysis_output.txt"
    
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("  LEGAL DOCUMENT ANALYSIS REPORT\n")
            f.write("="*70 + "\n\n")
            
            for analysis_type, result in analyses.items():
                f.write("="*70 + "\n")
                f.write(f"  {analysis_type.upper()}\n")
                f.write("="*70 + "\n\n")
                f.write(result + "\n\n")
        
        print(f"✅ Analysis saved to: {output_path}")
    except Exception as e:
        print(f"❌ Error saving file: {e}")


def main():
    """Main application entry point"""
    
    # Get document input
    document_text = get_document_input()
    
    # Check model exists
    print("\n" + "="*70)
    print("  Loading Model")
    print("="*70)
    check_model_exists()
    
    # Load model with larger context window for legal documents
    print("\nLoading model...")
    llm = Llama(
        model_path=str(MODEL_PATH),
        n_ctx=LEGAL_CONTEXT_SIZE,
        n_gpu_layers=-1,  # Use GPU if available
        verbose=False
    )
    print("✓ Model loaded\n")
    
    # Check document size and chunk if necessary
    chunks = chunk_document(document_text, llm)
    
    # If document is chunked, analyze first chunk (or combine chunks for summary)
    if len(chunks) > 1:
        print(f"\n⚠️  Note: Analyzing first chunk ({len(chunks)} total chunks)")
        print("   For full document analysis, consider using a model with larger context window.")
        document_to_analyze = chunks[0]
    else:
        document_to_analyze = document_text
    
    # Define analysis types and their system prompts - OPTIMIZED FOR PRECISION AND BREVITY
    analysis_configs = {
        "Executive Summary": """You are a legal document analyst. Provide an extremely brief executive summary in 2-3 sentences maximum. 
State only: main purpose, key parties, primary legal implications. Be precise and concise. No filler words.""",
        
        "Key Points": """You are a legal document analyst. List ONLY the essential key points as brief bullet points. 
Maximum 5-7 points. Include only: critical obligations, key rights, important deadlines, essential terms. 
One line per point. No explanations.""",
        
        "Ambiguous Language": """You are a legal document analyst. Identify ambiguous language ONLY. 
For each item: quote the phrase, state why ambiguous (one sentence). Maximum 3-5 items. 
Be extremely brief. No elaboration.""",
        
        "Risk Assessment": """You are a legal risk analyst. List risks in format: "Risk type: Brief description". 
Maximum 5 risks. Include only significant risks. One line per risk. No categorization or elaboration.""",
        
        "Obligations and Requirements": """You are a legal document analyst. List obligations as: "Party: Obligation (deadline/amount if specified)". 
Maximum 7 items. Only essential obligations. One line per item. No organization or grouping.""",
        
        "Entity Extraction": """You are a legal document analyst. Extract entities in format:
Parties: [names/roles]
Dates: [deadlines]
Amounts: [monetary terms]
Locations: [jurisdictions]
Be extremely brief. List only if present. One line per category."""
    }
    
    # Perform all analyses
    analyses = {}
    total_tokens = 0
    
    try:
        for analysis_type, system_prompt in analysis_configs.items():
            result = analyze_section(llm, document_to_analyze, analysis_type, system_prompt)
            analyses[analysis_type] = result
            
            # Estimate tokens (rough approximation)
            result_tokens = len(llm.tokenize(result.encode('utf-8')))
            total_tokens += result_tokens
        
        # Display formatted output
        format_output(analyses)
        
        # Show statistics
        print("\n" + "="*70)
        print("  Statistics")
        print("="*70)
        doc_tokens = len(llm.tokenize(document_to_analyze.encode('utf-8')))
        print(f"Document tokens: {doc_tokens}")
        print(f"Analysis tokens: ~{total_tokens}")
        print(f"Total tokens: ~{doc_tokens + total_tokens}")
        
        # Option to save
        save_output(analyses)
        
        print("\n✓ Analysis complete")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Analysis interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

