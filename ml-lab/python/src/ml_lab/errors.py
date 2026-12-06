"""Codes de sortie communs aux CLI Python, Go et Rust.

Le même tableau figure dans docs/GUIDE.md. Ne réutilise pas un code pour un autre sens :
les scripts (bootstrap, parity, doctor) s'appuient dessus.
"""

EXIT_OK = 0  # succès (y compris --on-error skip avec des lignes rejetées)
EXIT_FAILURE = 1  # erreur interne inattendue ou vérification échouée
EXIT_USAGE = 2  # arguments invalides (convention argparse, flag de Go et clap)
EXIT_MODEL = 3  # modèle introuvable, illisible ou non conforme au contrat
EXIT_INPUT = 4  # entrées introuvables ou ligne invalide en mode --on-error fail
EXIT_NOT_IMPLEMENTED = 5  # étape du pipeline pas encore écrite
