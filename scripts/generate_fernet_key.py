"""Print a Fernet key suitable for FERNET_KEY=. Run: python scripts/generate_fernet_key.py"""

from __future__ import annotations

from cryptography.fernet import Fernet

if __name__ == "__main__":
    print(Fernet.generate_key().decode())
