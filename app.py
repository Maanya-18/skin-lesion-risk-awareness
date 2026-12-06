                        profile_id=profile_id,
                        predicted_class=result["class_code"],
                        confidence=result["confidence"],
                    )
                    if previous_conditions.strip():
                        add_health_history(profile_id, previous_conditions.strip())
                    st.success("Model prediction completed.")
                except FileNotFoundError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Could not complete analysis: {exc}")

    result = st.session_state.get("latest_result")
    if result:
        st.divider()
        st.subheader("Model output")
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted category", result["class_code"])
        c2.metric("Model confidence", f'{result["confidence"] * 100:.1f}%')
        c3.metric("Class label", result["class_name"])
        st.caption(
            "The confidence score describes the model's output for this image. "
            "It is not the probability that a person has a disease."
        )

        with st.expander("See all class scores"):
            st.bar_chart(result["scores"])

        st.subheader("Educational explanation")
        st.warning(
            "This is an experimental image-classification result, not a diagnosis. "
            "Do not use it to decide treatment or delay medical care."
        )
        send_to_llm = st.checkbox(
            "I understand that the prediction and the history shown below will be sent "
            "to the configured LLM provider to generate an explanation.",
            value=False,
        )
        if st.button("Generate educational explanation", disabled=not send_to_llm):
            profile = st.session_state.get("latest_profile_id", "")
            history_records = get_health_history(profile)
            history_text = "\n".join(item["note"] for item in history_records[-5:])
            with st.spinner("Preparing educational information..."):
                explanation = generate_explanation(
                    class_code=result["class_code"],
                    class_name=result["class_name"],
                    confidence=result["confidence"],
                    history=history_text,
                )
            st.markdown(explanation)
        elif not send_to_llm:
            st.caption("Enable the consent checkbox above before sending information to the LLM.")

elif page == "Health history":
    st.markdown('<div class="hero"><h1>Your saved history</h1><p>Review or remove information stored locally by this prototype.</p></div>', unsafe_allow_html=True)
    profile_id = st.text_input("Profile ID", value="demo-user").strip()
    if profile_id:
        st.subheader("Previously saved notes")
        history = get_health_history(profile_id)
        if history:
            for item in reversed(history):
                st.markdown(
                    f'<div class="soft-card"><b>{item["created_at"]}</b><br>{item["note"]}</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.info("No saved health-history notes for this Profile ID.")
        st.subheader("Previous model analyses")
        analyses = get_analyses(profile_id)
        if analyses:
            st.dataframe(analyses, use_container_width=True, hide_index=True)
        else:
            st.info("No previous analyses for this Profile ID.")
        st.divider()
        st.subheader("Add a history note")
        new_note = st.text_area("Self-reported note", key="new_history_note")
        if st.button("Save note"):
            if new_note.strip():
                add_health_history(profile_id, new_note.strip())
                st.success("Note saved to the local database.")
                st.rerun()
            else:
                st.error("Enter a note before saving.")
        if st.button("Delete all data for this Profile ID", type="secondary"):
            st.session_state["confirm_delete"] = True
        if st.session_state.get("confirm_delete"):
            st.warning("This permanently deletes this profile's saved notes and analyses from the local SQLite database.")
            confirm = st.checkbox("I confirm that I want to delete this profile's data.")
            if st.button("Confirm deletion", disabled=not confirm):
                delete_profile_data(profile_id)
                st.session_state["confirm_delete"] = False
                st.success("Profile data deleted.")
                st.rerun()

else:
    st.markdown('<div class="hero"><h1>About Skin Guard</h1><p>A student prototype combining image classification, language-model explanations and local history.</p></div>', unsafe_allow_html=True)
    st.markdown("""
    ### How the system works
    1. **HAM10000 dataset:** labelled dermatoscopic images are used to train and evaluate the classifier.
    2. **CNN / MobileNetV2:** the trained image model outputs scores across seven dataset categories.
    3. **Python backend:** validates and preprocesses the uploaded image, runs inference and stores results.
    4. **LLM integration:** converts the model output into general educational language. It must not prescribe a cure or diagnose.
    5. **Persistent memory:** SQLite stores user-consented, self-reported notes and previous model outputs. Relevant notes can be retrieved for later explanations.

    ### Important limitations
    - HAM10000 contains dermatoscopic images; ordinary phone photographs may be out of distribution.
    - The seven labels are dataset categories, not a complete assessment of skin health.
    - A model prediction is not a medical diagnosis and its confidence score is not a clinical risk probability.
    - No exact cure or recovery timeline can be determined from this prototype.
    - Seek assessment from a qualified healthcare professional for a changing, concerning or persistent skin lesion.
    """)
    st.markdown("### HAM10000 class codes")
    st.dataframe(
        [
            {"Code": "akiec", "Category": "Actinic keratoses / intraepithelial carcinoma"},
            {"Code": "bcc", "Category": "Basal cell carcinoma"},
            {"Code": "bkl", "Category": "Benign keratosis-like lesions"},
            {"Code": "df", "Category": "Dermatofibroma"},
            {"Code": "mel", "Category": "Melanoma"},
            {"Code": "nv", "Category": "Melanocytic nevi"},
            {"Code": "vasc", "Category": "Vascular lesions"},
        ],
        use_container_width=True,
        hide_index=True,
    )
