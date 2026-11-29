"""Initialize viewer camera group assignments to an empty list."""


def migrate(migrator, database, fake=False, **kwargs):
    migrator.sql("""ALTER TABLE "user" ADD COLUMN "camera_groups" JSON
                    NOT NULL DEFAULT '[]'""")


def rollback(migrator, database, fake=False, **kwargs):
    migrator.sql('ALTER TABLE "user" DROP COLUMN "camera_groups"')
