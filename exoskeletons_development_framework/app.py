import gradio as gr

# Shared state to hold data across user journey steps
# We'll store the PDF path, video data, and generated training data here.
shared_state = gr.State({
    "pdf_path": None,
    "video_urls": [],
    "training_data": None
})

def create_sidebar():
    """Creates the navigation sidebar for the application."""
    with gr.Column(scale=1):
        gr.Markdown("## User Journey")
        upload_btn = gr.Button("1. Upload WSOS PDF")
        process_btn = gr.Button("2. Process & Find Videos")
        generate_btn = gr.Button("3. Generate Training Data")
    return upload_btn, process_btn, generate_btn

with gr.Blocks(theme=gr.themes.Default(primary_hue="blue")) as demo:
    with gr.Row():
        # Sidebar will be on the left
        upload_button, process_button, generate_button = create_sidebar()

        # Main content area will be on the right
        with gr.Column(scale=4):

            # Route for the initial PDF upload page
            with demo.route("/", "/upload"):
                gr.Markdown("### Step 1: Upload WSOS Standard Specification")
                gr.Markdown("Upload the WorldSkills Standard Specification PDF document. This will be used to extract the necessary context for finding relevant training videos.")
                pdf_upload_input = gr.File(label="Upload WSOS PDF", file_types=[".pdf"])
                upload_status = gr.Textbox(label="Status", interactive=False)

                def upload_pdf(pdf_file, state):
                    if pdf_file is not None:
                        state["pdf_path"] = pdf_file.name
                        return state, f"Successfully uploaded: {pdf_file.name}"
                    return state, "Upload failed or no file selected."

                pdf_upload_input.upload(upload_pdf, [pdf_upload_input, shared_state], [shared_state, upload_status])

            # Route for the processing and video search page
            with demo.route("/process"):
                gr.Markdown("### Step 2: Process PDF and Find Videos")
                gr.Markdown("This step will process the uploaded PDF, extract context, and use it to find relevant YouTube videos for training.")
                process_action_btn = gr.Button("Start Processing")
                process_status = gr.Textbox(label="Status", interactive=False)
                video_results_display = gr.Textbox(label="Found Video URLs", interactive=False)

                def process_and_find_videos(state):
                    if not state.get("pdf_path"):
                        return state, "Please upload a PDF first.", ""
                    
                    # Placeholder for RAG, Perplexity, and Tavily logic
                    # In a real implementation, this would involve complex backend calls.
                    state["video_urls"] = [
                        "https://www.youtube.com/watch?v=example1",
                        "https://www.youtube.com/watch?v=example2"
                    ]
                    return state, "Processing complete. Found 2 videos.", "\n".join(state["video_urls"])

                process_action_btn.click(process_and_find_videos, shared_state, [shared_state, process_status, video_results_display])

            # Route for the training data generation page
            with demo.route("/generate"):
                gr.Markdown("### Step 3: Generate Training Data")
                gr.Markdown("This step will scan the found videos, summarize them, and generate structured training data.")
                generate_action_btn = gr.Button("Generate Training Data")
                generation_status = gr.Textbox(label="Status", interactive=False)
                training_data_output = gr.Textbox(label="Generated Training Data", interactive=False)

                def generate_training_data(state):
                    if not state.get("video_urls"):
                        return state, "No videos found. Please complete the previous step.", ""
                    
                    # Placeholder for video scanning and LLM summarization
                    state["training_data"] = "Generated training data based on video content..."
                    return state, "Training data generated successfully.", state["training_data"]

                generate_action_btn.click(generate_training_data, shared_state, [shared_state, generation_status, training_data_output])

    # Connect sidebar buttons to navigate between routes
    upload_button.click(lambda: gr.navigation.push("/upload"))
    process_button.click(lambda: gr.navigation.push("/process"))
    generate_button.click(lambda: gr.navigation.push("/generate"))

if __name__ == "__main__":
    demo.launch()

