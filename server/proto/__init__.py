"""The chat protocol. Inkling-2 has no Jinja template in use: inkling_encoding.py is vLLM's render_inkling2_messages
(the model maker's renderer, messages straight to token ids; NOTICE). Common: tokens.py (the tokenizer without its added
tokens for client text), stream.py (the detokeniser), render.py (the Jinja path, not used here). The reply's block
grammar (tokenizer_config.json response_template) is parsed in server/chat_model.py."""
