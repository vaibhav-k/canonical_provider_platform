"""
Approaches for recovering missing or invalid NPIs on provider records.

An NPI (National Provider Identifier) is the 10-digit ID of a US healthcare provider.
Many source records lack one or carry a wrong one. This package tries several ways to
find the right NPI and measures each against a known answer.

How the modules fit together, from the data to the result:

* ``defaults``: default threshold, margin and limits that several modules share.
* ``npi``: checks whether a string is a well-formed NPI.
* ``normalize``: turns messy names, addresses and phone numbers into comparable form.
* ``scoring``: scores how alike two normalised records are (rules, not learned).
* ``matchers``: finds the best NPI for a record (registry, pool, ensemble).
* ``learned``: the same scoring step, but with a trained classifier.
* ``evaluate``: applies a confidence threshold, scores the decisions, adds
  confidence intervals and picks a threshold on a separate tuning split.
* ``abstain``: learns when a prediction is likely right, so the system can abstain.
* ``stress``: degrades the registry, pool and test records to make the data harder.
* ``pipeline``: loads the data and builds an approach by name.
* ``settings``, ``prompts``, ``llm``, ``adjudicate``, ``embedding``: the optional Azure
  OpenAI approaches (``.env`` settings, the chat model's instructions, the request
  budget, the borderline-record adjudicator and the embedding matcher).
* ``cli``: the ``npifinder`` command that runs and compares approaches.
* ``demo``: the ``npifinder-demo`` command, a local web page that runs the Azure
  approaches on the sample data.
"""

__version__ = "0.7.11"
