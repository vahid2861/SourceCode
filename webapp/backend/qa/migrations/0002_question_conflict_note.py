from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("qa", "0001_initial"),
    ]

    operations = [
        migrations.AddField(
            model_name="question",
            name="conflict_note",
            field=models.TextField(blank=True, default=""),
        ),
    ]
