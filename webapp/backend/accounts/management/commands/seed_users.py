from django.core.management.base import BaseCommand
from django.contrib.auth import get_user_model

User = get_user_model()

SEED = [
    # username, password, role, display_name, is_staff, is_superuser
    ("admin",     "admin1234", User.Role.ADMIN,     "مدیر سیستم",   True,  True),
    ("personnel", "personnel1234", User.Role.PERSONNEL, "کارشناس پشتیبانی", True, False),
    ("user",      "user1234",  User.Role.USER,      "کاربر نمونه",   False, False),
]

class Command(BaseCommand):
    help = "ساخت کاربرانِ نمونه (admin / personnel / user)"

    def handle(self, *args, **options):
        for username, password, role, display, is_staff, is_super in SEED:
            user, created = User.objects.get_or_create(username=username)
            user.role = role
            user.display_name = display
            user.is_staff = is_staff
            user.is_superuser = is_super
            user.set_password(password)
            user.save()
            tag = "ساخته شد" if created else "به‌روزرسانی شد"
            self.stdout.write(self.style.SUCCESS(
                f"{tag}: {username} / {password}  (نقش: {role})"
            ))
