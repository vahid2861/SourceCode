from django.contrib.auth.models import AbstractUser
from django.db import models

class User(AbstractUser):

    class Role(models.TextChoices):
        USER = "user", "کاربر"
        PERSONNEL = "personnel", "پرسنل"
        ADMIN = "admin", "مدیر"

    role = models.CharField(
        max_length=20, choices=Role.choices, default=Role.USER
    )
    display_name = models.CharField(max_length=150, blank=True)

    @property
    def is_personnel(self) -> bool:
        return self.role in (self.Role.PERSONNEL, self.Role.ADMIN) or self.is_staff

    def __str__(self):
        return f"{self.username} ({self.get_role_display()})"
