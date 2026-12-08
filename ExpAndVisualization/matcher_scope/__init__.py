"""The matcher scope: the cost and accuracy of the stage 3 matchers as the box they match grows, from the per-photo steps of a copy of the scope run
(results/matcher_scope/input: run.json, units/<photo>/steps.csv, the report tables the checks compare against). `steps` reads and reduces the steps, `report` writes the
cost table (markdown and LaTeX) and the figures. Nothing is measured here."""
