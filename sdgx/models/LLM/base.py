import pandas as pd

from sdgx.exceptions import SynthesizerInitError
from sdgx.models.base import SynthesizerModel
from sdgx.utils import logger


class LLMBaseModel(SynthesizerModel):
    """
    This is a base class for generating synthetic data using LLM (Large Language Model).

    Note:
    - When using the data loader, the original data is transformed to pd.DataFrame format for subsequent processing.
    - It is not recommended to use this model with large data tables due to excessive token consumption in some expensive LLM service.
    - Generating data based on metadata is a potential way to generate data that cannot be made public and contains sensitive information.
    """

    use_raw_data = False
    """
    By default, we use raw_data for data access.

    When using the data loader, due to the need of randomization operation, we currently use the `.load_all()` to transform the original data to pd.DataFrame format for subsequent processing.

    Due to the characteristics of the OpenAI GPT service, we do not recommend running this model with large data tables, which will consume your tokens excessively.
    """

    use_metadata = False
    """
    In this model, we accept a data generation paradigm that only provides metadata.

    When only metadata is provided, sdgx will format the metadata of the data set into a message and transmit it to GPT, and GPT will generate similar data based on what it knows.

    This is a potential way to generate data that cannot be made public and contains sensitive information.
    """

    _metadata = None
    """
    the metadata.
    """

    _raw_data = None
    """
    the raw data DataFrame (when fitted with raw data or dataloader).
    """

    off_table_features = []
    """
    * Experimental Feature

    Whether infer data columns that do not exist in the real data table, the effect may not be very good.
    """

    prompts = {
        "message_prefix": """Suppose you are the best data generating model in this world, we have some data samples with the following information:\n\n""",
        "message_suffix": """\nGenerate synthetic data samples based on the above information and your knowledge, each sample should be output on one line (do not output in multiple lines), the output format of the sample is the same as the example in this message, such as "column_name_1 is value_1", the count of the generated data samples is """,
        "system_role_content": "You are a powerful synthetic data generation model.",
    }
    """
    Prompt words for generating data (preliminary version, improvements welcome).
    """

    columns = []
    """
    The columns of the data set.
    """

    dataset_description = ""
    """
    The description of the data set.
    """

    _responses = []
    """
    A list to store the responses received from the LLM.
    """

    _message_list = []
    """
    A list to store the messages used to ask LLM.
    """

    def _check_access_type(self):
        """
        Checks the data access type.

        Raises:
            SynthesizerInitError: If data access type is not specified or if duplicate data access type is found.
        """
        if self.use_dataloader == self.use_raw_data == self.use_metadata == False:
            raise SynthesizerInitError(
                "Data access type not specified, please use `use_raw_data: bool` or `use_dataloader: bool` to specify data access type."
            )
        if self.use_dataloader == self.use_raw_data == True:
            raise SynthesizerInitError("Duplicate data access type found.")

    def _describe_column_tags(self, column: str) -> list[str]:
        """Return human-readable type tags for a column from metadata or raw_data."""
        tags: list[str] = []
        if self._metadata is not None:
            for tag in self._metadata.query(column):
                label = tag.removesuffix("_columns") if tag.endswith("_columns") else tag
                if label not in tags:
                    tags.append(label)
        if not tags and self._raw_data is not None and column in self._raw_data.columns:
            dtype = self._raw_data[column].dtype
            if pd.api.types.is_bool_dtype(dtype):
                tags.append("bool")
            elif pd.api.types.is_integer_dtype(dtype):
                tags.append("int")
            elif pd.api.types.is_float_dtype(dtype):
                tags.append("float")
            elif pd.api.types.is_datetime64_any_dtype(dtype):
                tags.append("datetime")
            else:
                tags.append("discrete")
        return tags or ["unknown"]

    def _describe_column_stats(self, column: str, tags: list[str]) -> list[str]:
        """Return statistical/format details for a single column."""
        details: list[str] = []
        if self._metadata is not None:
            if column in getattr(self._metadata, "primary_keys", set()):
                details.append("primary_key=True")
            dt_fmt = getattr(self._metadata, "datetime_format", {}).get(column)
            if dt_fmt:
                details.append(f"datetime_format={dt_fmt}")
            num_fmt = getattr(self._metadata, "numeric_format", {}).get(column)
            if num_fmt:
                details.append(f"numeric_format={num_fmt}")

        if self._raw_data is None or column not in self._raw_data.columns:
            return details

        raw_series = self._raw_data[column]
        missing_count = int(raw_series.isna().sum())
        if missing_count > 0:
            details.append(f"missing={missing_count}/{len(raw_series)}")

        series = raw_series.dropna()
        if series.empty:
            details.append("all values missing")
            return details

        if "id" in tags:
            details.append(f"unique_count={series.nunique()}")
            details.append(f"example={series.iloc[0]!r}")
            if not ("int" in tags or "float" in tags or "datetime" in tags):
                return details

        if "datetime" in tags or pd.api.types.is_datetime64_any_dtype(series):
            dt_series = (
                series
                if pd.api.types.is_datetime64_any_dtype(series)
                else pd.to_datetime(series, errors="coerce").dropna()
            )
            if not dt_series.empty:
                details.append(f"start={dt_series.min()}")
                details.append(f"end={dt_series.max()}")
            return details

        if "bool" in tags or pd.api.types.is_bool_dtype(series):
            counts = series.value_counts().to_dict()
            details.append(f"value_counts={counts}")
            return details

        if (
            "int" in tags
            or "float" in tags
            or (pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series))
        ):
            numeric_series = pd.to_numeric(series, errors="coerce").dropna()
            if not numeric_series.empty:
                details.append(f"min={numeric_series.min():.4g}")
                details.append(f"max={numeric_series.max():.4g}")
                details.append(f"mean={numeric_series.mean():.4g}")
                if len(numeric_series) > 1:
                    details.append(f"std={numeric_series.std():.4g}")
                q25, q50, q75 = numeric_series.quantile([0.25, 0.5, 0.75])
                details.append(f"quartiles(25%/50%/75%)=({q25:.4g}, {q50:.4g}, {q75:.4g})")
            return details

        # Categorical / discrete / text fallback
        nunique = int(series.nunique())
        details.append(f"unique_count={nunique}")
        top_values = series.value_counts().head(10).index.tolist()
        if nunique <= 10:
            details.append(f"categories={top_values}")
        else:
            details.append(f"top_categories={top_values}")
        return details

    def _form_columns_description(self) -> str:
        """
        Form a text description of each column (type, range/distribution, categories,
        datetime span/format, or ID info) from raw_data and/or metadata for LLM prompts.

        Returns:
            str: A formatted column description string, or empty string if unavailable.
        """
        if self._metadata is None and self._raw_data is None:
            logger.info("No metadata or raw_data available for column descriptions.")
            return ""

        columns = list(self.columns) if self.columns else []
        if not columns and self._metadata is not None:
            columns = list(self._metadata.column_list)
        if not columns and self._raw_data is not None:
            columns = list(self._raw_data.columns)

        if not columns:
            return ""

        lines = ["\nColumn descriptions:"]
        for col in columns:
            tags = self._describe_column_tags(col)
            details = self._describe_column_stats(col, tags)
            type_str = ", ".join(tags)
            detail_str = f" ({'; '.join(details)})" if details else ""
            lines.append(f"- {col}: type={type_str}{detail_str}")

        return "\n".join(lines) + "\n"

    def _form_message_with_offtable_features(self):
        """
        This function forms a message with off-table features.

        If there are more off-table columns, additional processing is excuted here.
        """
        if self.off_table_features:
            logger.info(f"Use off_table_feature = {self.off_table_features}.")
            return f"Also, you should try to infer another {len(self.off_table_features)} columns based on your knowledge, the name of these columns are : {self.off_table_features}, attach these columns after the original table. \n"
        else:
            logger.info("No off_table_feature needed in current model.")
            return ""

    def _form_dataset_description(self):
        """
        This function is used to form the dataset description.

        Returns:
            str: The description of the generated table.
        """
        if self.dataset_description:
            logger.info(f"Use dataset_description = {self.dataset_description}.")
            return "\nThe description of the generated table is " + self.dataset_description + "\n"
        else:
            logger.info("No dataset_description given in current model.")
            return ""
