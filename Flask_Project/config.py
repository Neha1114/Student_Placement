import os

class Config:

    SECRET_KEY = "studentplacementproject2026"

    UPLOAD_FOLDER = "uploads"

    MAX_CONTENT_LENGTH = 10 * 1024 * 1024

    ALLOWED_EXTENSIONS = {"csv", "xlsx", "xls"}