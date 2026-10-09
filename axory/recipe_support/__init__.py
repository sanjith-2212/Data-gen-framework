"""Code shared by several curated recipes.

Lives outside `axory/recipes/` on purpose: `recipes.sync()` treats every `.py`
in that directory as a recipe and copies it into the solver's cache under its
own slug, so a helper module there would be installed as a (broken) recipe.
Only recipes that run in the shared venv may import from here — an
`ISOLATED_ENV` recipe executes in its own interpreter without the repository
on its path.
"""
