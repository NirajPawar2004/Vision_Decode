# Decode Vision — Privacy & Security Policy

## Core Privacy Commitments

1. **100% Local Processing:** All handwriting images, PDF documents, writer profiles, trained writer models, and recognition requests are processed exclusively on the user's computer. Decode Vision never uploads handwriting data to third-party cloud APIs or external telemetry servers.
2. **Strict Loopback Binding:** The local FastAPI engine binds strictly to `127.0.0.1` (loopback) and rejects non-local `Host` headers.
3. **Explicit Origin Authorization:** Public web frontends (such as the Netlify hosted interface) cannot read private writer profiles or invoke inference without an explicit user-approved 6-digit loopback pairing confirmation (`http://127.0.0.1:8765/pair`).
4. **No Feature Leakage of Personal Metadata:** Writer full names, ages, notes, filenames, and optional profile photographs are stored strictly for display in local SQLite and are never used as machine learning input features.
5. **Participant Consent & Right to Deletion:**
   - Profiles require explicit consent confirmation before participating in model training.
   - Deleting a writer permanently removes raw uploads, preprocessed patches, SQLite records, and stored embeddings, and automatically invalidates affected Handwriting DNA checkpoints.
6. **Ethical Scope:** Handwriting DNA is restricted to consented educational and research demonstrations. It provides probabilistic similarity estimates and must not be used for disciplinary enforcement, surveillance, or forensic proof of authorship.
