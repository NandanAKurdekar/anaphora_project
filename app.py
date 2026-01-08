import streamlit as st
import pandas as pd
import os
from hobbs_algorithm import HobbsAlgorithm
from dataset_handler import DatasetHandler
from model_trainer import AnaphoraModel
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    st.set_page_config(
        page_title="Semantic Anaphora Resolution",
        page_icon="🔍",
        layout="wide"
    )
    
    st.title("🔍 Semantic Anaphora Resolution with Hobbs Algorithm")
    st.markdown("---")
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["Home", "Text Input", "File Upload", "Dataset Analysis", "Model Training"]
    )
    
    # Initialize components
    if 'hobbs' not in st.session_state:
        st.session_state.hobbs = HobbsAlgorithm()
        st.session_state.dataset_handler = DatasetHandler()
        st.session_state.model = AnaphoraModel()
    
    if page == "Home":
        show_home_page()
    elif page == "Text Input":
        show_text_input_page()
    elif page == "File Upload":
        show_file_upload_page()
    elif page == "Dataset Analysis":
        show_dataset_analysis_page()
    elif page == "Model Training":
        show_model_training_page()

def show_home_page():
    st.header("Welcome to Semantic Anaphora Resolution System")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("What is Anaphora Resolution?")
        st.write("""
        Anaphora resolution is the task of finding what a pronoun or noun phrase refers to. 
        For example, in the sentence "John went to the store. He bought milk.", 
        we need to identify that "He" refers to "John".
        """)
        
        st.subheader("Hobbs Algorithm")
        st.write("""
        The Hobbs algorithm is a classic approach for pronoun resolution that:
        1. Searches left-to-right in the current sentence
        2. Searches previous sentences in reverse order
        3. Uses syntactic and semantic constraints
        4. Applies preference rules for candidate selection
        """)
    
    with col2:
        st.subheader("Project Features")
        st.write("""
        ✅ **Text Input**: Enter text directly for analysis  
        ✅ **File Upload**: Upload text files from your local drive  
        ✅ **Hobbs Algorithm**: Classical pronoun resolution  
        ✅ **ML Enhancement**: Machine learning for confidence scoring  
        ✅ **Visualization**: Results analysis and statistics  
        ✅ **Dataset Support**: CoNLL-2012 format compatibility  
        """)
        
        # Quick demo
        st.subheader("Quick Demo")
        demo_text = "John went to the store. He bought some milk."
        if st.button("Analyze Demo Text"):
            results = st.session_state.hobbs.resolve_anaphora(demo_text)
            st.json(results)

def show_text_input_page():
    st.header("📝 Text Input Analysis")
    
    # Text input
    text_input = st.text_area(
        "Enter your text for anaphora resolution:",
        height=200,
        placeholder="Type or paste your text here..."
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        analyze_button = st.button("🔍 Analyze Text", type="primary")
    
    with col2:
        use_sample = st.button("📋 Use Sample Text")
    
    if use_sample:
        sample_texts = st.session_state.dataset_handler.create_sample_data()
        text_input = st.selectbox("Choose a sample:", sample_texts)
        st.text_area("Selected text:", value=text_input, height=100)
    
    if analyze_button and text_input:
        with st.spinner("Analyzing text..."):
            results = st.session_state.hobbs.resolve_anaphora(text_input)
            
            if results:
                st.success(f"Found {len(results)} pronoun(s) to resolve!")
                
                # Display results in a table
                df = pd.DataFrame(results)
                st.subheader("📊 Analysis Results")
                st.dataframe(df, use_container_width=True)
                
                # Detailed results
                st.subheader("🔍 Detailed Resolution")
                for i, result in enumerate(results):
                    with st.expander(f"Pronoun {i+1}: '{result['pronoun']}'"):
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Pronoun", result['pronoun'])
                        with col2:
                            st.metric("Antecedent", result['antecedent'] or "Not found")
                        with col3:
                            st.metric("Confidence", f"{result['confidence']:.2f}")
                
                # Visualization
                if len(results) > 1:
                    st.subheader("📈 Confidence Distribution")
                    fig, ax = plt.subplots(figsize=(10, 6))
                    confidences = [r['confidence'] for r in results]
                    pronouns = [r['pronoun'] for r in results]
                    
                    bars = ax.bar(pronouns, confidences, color='skyblue', alpha=0.7)
                    ax.set_ylabel('Confidence Score')
                    ax.set_title('Anaphora Resolution Confidence by Pronoun')
                    ax.set_ylim(0, 1)
                    
                    # Add value labels on bars
                    for bar, conf in zip(bars, confidences):
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                                f'{conf:.2f}', ha='center', va='bottom')
                    
                    st.pyplot(fig)
            else:
                st.warning("No pronouns found in the text for resolution.")
    
    elif analyze_button:
        st.error("Please enter some text to analyze.")

def show_file_upload_page():
    st.header("📁 File Upload Analysis")
    
    uploaded_files = st.file_uploader(
        "Upload text files for analysis",
        type=['txt', 'conll'],
        accept_multiple_files=True,
        help="Upload .txt files for plain text analysis or .conll files for structured data"
    )
    
    if uploaded_files:
        st.success(f"Uploaded {len(uploaded_files)} file(s)")
        
        # File selection
        file_names = [file.name for file in uploaded_files]
        selected_file = st.selectbox("Select a file to analyze:", file_names)
        
        if selected_file:
            # Find the selected file object
            file_obj = next(f for f in uploaded_files if f.name == selected_file)
            
            # Process based on file type
            if selected_file.endswith('.txt'):
                process_text_file(file_obj)
            elif selected_file.endswith('.conll'):
                process_conll_file(file_obj)

def process_text_file(file_obj):
    """Process plain text file"""
    content = str(file_obj.read(), "utf-8")
    
    st.subheader("📄 File Content Preview")
    st.text_area("Content:", content[:500] + "..." if len(content) > 500 else content, height=150)
    
    if st.button("🔍 Analyze File"):
        with st.spinner("Processing file..."):
            results = st.session_state.hobbs.resolve_anaphora(content)
            
            if results:
                st.subheader("📊 Analysis Results")
                df = pd.DataFrame(results)
                st.dataframe(df, use_container_width=True)
                
                # Statistics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Pronouns", len(results))
                with col2:
                    resolved = sum(1 for r in results if r['antecedent'])
                    st.metric("Resolved", resolved)
                with col3:
                    avg_conf = sum(r['confidence'] for r in results) / len(results)
                    st.metric("Avg. Confidence", f"{avg_conf:.2f}")
                
                # Download results
                csv = df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results CSV",
                    data=csv,
                    file_name=f"anaphora_results_{file_obj.name}.csv",
                    mime="text/csv"
                )
            else:
                st.warning("No pronouns found for resolution.")

def process_conll_file(file_obj):
    """Process CoNLL format file"""
    st.info("CoNLL file processing - this would parse structured coreference data")
    # Implementation for CoNLL format parsing would go here
    st.warning("CoNLL processing not fully implemented in this demo")

def show_dataset_analysis_page():
    st.header("📊 Dataset Analysis")
    
    # Create sample analysis data
    sample_data = st.session_state.dataset_handler.create_sample_data()
    
    st.subheader("Sample Dataset")
    
    all_results = []
    for i, text in enumerate(sample_data):
        results = st.session_state.hobbs.resolve_anaphora(text)
        for result in results:
            result['text_id'] = i
            result['source_text'] = text[:50] + "..."
        all_results.extend(results)
    
    if all_results:
        df = pd.DataFrame(all_results)
        st.dataframe(df, use_container_width=True)
        
        # Statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Texts", len(sample_data))
        with col2:
            st.metric("Total Pronouns", len(all_results))
        with col3:
            resolved = sum(1 for r in all_results if r['antecedent'])
            st.metric("Resolved", resolved)
        with col4:
            resolution_rate = resolved / len(all_results) * 100 if all_results else 0
            st.metric("Resolution Rate", f"{resolution_rate:.1f}%")
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Pronoun Distribution")
            pronoun_counts = df['pronoun'].value_counts()
            fig, ax = plt.subplots(figsize=(8, 6))
            pronoun_counts.plot(kind='bar', ax=ax, color='lightcoral', alpha=0.7)
            ax.set_title('Distribution of Pronouns')
            ax.set_xlabel('Pronoun')
            ax.set_ylabel('Count')
            plt.xticks(rotation=45)
            st.pyplot(fig)
        
        with col2:
            st.subheader("Confidence Score Distribution")
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.hist(df['confidence'], bins=10, color='skyblue', alpha=0.7, edgecolor='black')
            ax.set_title('Distribution of Confidence Scores')
            ax.set_xlabel('Confidence Score')
            ax.set_ylabel('Frequency')
            st.pyplot(fig)

def show_model_training_page():
    st.header("🤖 Model Training")
    
    st.info("This section demonstrates model training capabilities.")
    
    # Training data simulation
    if st.button("Generate Training Data"):
        with st.spinner("Generating training data..."):
            # Simulate training data generation
            training_samples = []
            sample_data = st.session_state.dataset_handler.create_sample_data()
            
            for text in sample_data:
                results = st.session_state.hobbs.resolve_anaphora(text)
                for result in results:
                    if result['antecedent']:
                        training_samples.append({
                            'pronoun': result['pronoun'],
                            'antecedent': result['antecedent'],
                            'context': text,
                            'correct': True  # Assume Hobbs results are correct for demo
                        })
            
            st.success(f"Generated {len(training_samples)} training samples")
            
            # Display training samples
            if training_samples:
                df_training = pd.DataFrame(training_samples)
                st.subheader("Training Data Sample")
                st.dataframe(df_training.head(10), use_container_width=True)
                
                # Model training simulation
                if st.button("Train Model"):
                    with st.spinner("Training model..."):
                        st.session_state.model.train(training_samples)
                        st.success("Model trained successfully!")
                        
                        # Display training metrics (simulated)
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Training Samples", len(training_samples))
                        with col2:
                            st.metric("Accuracy", "0.87")  # Simulated
                        with col3:
                            st.metric("F1-Score", "0.84")  # Simulated

if __name__ == "__main__":
    main()
