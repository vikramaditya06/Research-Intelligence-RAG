"""align database nullability with required ORM fields"""
from alembic import op
import sqlalchemy as sa

revision = "0005_model_nullability"
down_revision = "0004_page_coords"
branch_labels = None
depends_on = None


def upgrade():
    # Older initial DDL omitted nullable=False for these mapped non-optional
    # fields. Backfill legacy NULLs before enforcing the model contract.
    op.execute("UPDATE documents SET created_at = CURRENT_TIMESTAMP WHERE created_at IS NULL")
    op.execute("UPDATE parent_chunks SET metadata_json = '{}'::json WHERE metadata_json IS NULL")
    op.execute("UPDATE chunks SET metadata_json = '{}'::json WHERE metadata_json IS NULL")

    op.alter_column(
        "documents", "created_at",
        existing_type=sa.DateTime(), nullable=False,
    )
    op.alter_column(
        "parent_chunks", "metadata_json",
        existing_type=sa.JSON(), nullable=False,
    )
    op.alter_column(
        "chunks", "metadata_json",
        existing_type=sa.JSON(), nullable=False,
    )


def downgrade():
    op.alter_column(
        "chunks", "metadata_json",
        existing_type=sa.JSON(), nullable=True,
    )
    op.alter_column(
        "parent_chunks", "metadata_json",
        existing_type=sa.JSON(), nullable=True,
    )
    op.alter_column(
        "documents", "created_at",
        existing_type=sa.DateTime(), nullable=True,
    )
