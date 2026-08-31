import io
import logging
import pandas as pd

logger = logging.getLogger(__name__)


def load_csv(uploaded_file) -> pd.DataFrame:
    """
    Safely load a CSV file from an uploaded Streamlit file object, filepath, or bytes buffer.
    Handles encodings (UTF-8, Latin-1 fallback), strips column whitespaces, and verifies content.
    """
    if uploaded_file is None:
        raise ValueError("No file provided for upload.")

    # Read bytes buffer
    try:
        if hasattr(uploaded_file, "getvalue"):
            content_bytes = uploaded_file.getvalue()
        elif isinstance(uploaded_file, str):
            with open(uploaded_file, "rb") as f:
                content_bytes = f.read()
        elif hasattr(uploaded_file, "read"):
            content_bytes = uploaded_file.read()
        else:
            raise TypeError("Unsupported file upload format.")
    except Exception as e:
        logger.error(f"Error reading file buffer: {e}", exc_info=True)
        raise ValueError(f"Could not read uploaded file: {str(e)}")

    if not content_bytes or len(content_bytes.strip()) == 0:
        raise ValueError("The uploaded CSV file is empty (0 bytes).")

    # Try UTF-8 first, fallback to Latin-1 / ISO-8859-1
    try:
        df = pd.read_csv(io.BytesIO(content_bytes), encoding="utf-8")
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(io.BytesIO(content_bytes), encoding="latin-1")
        except Exception as e:
            logger.error(f"Error decoding CSV file: {e}", exc_info=True)
            raise ValueError("The uploaded file could not be decoded as valid text/CSV.")
    except pd.errors.EmptyDataError:
        raise ValueError("The uploaded file does not contain any tabular data or header.")
    except pd.errors.ParserError as e:
        logger.error(f"CSV Parser Error: {e}", exc_info=True)
        raise ValueError("The uploaded file is malformed and could not be parsed as a standard CSV.")
    except Exception as e:
        logger.error(f"Unexpected error loading CSV: {e}", exc_info=True)
        raise ValueError(f"Error reading CSV content: {str(e)}")

    if df.empty or len(df.columns) == 0:
        raise ValueError("The uploaded CSV file contains no data rows or columns.")

    # Clean column names (strip whitespace and stringify)
    df.columns = [str(c).strip() if pd.notna(c) else f"Unnamed_{i}" for i, c in enumerate(df.columns)]

    return df
