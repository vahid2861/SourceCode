from rest_framework.permissions import BasePermission

class IsPersonnel(BasePermission):

    message = "دسترسی فقط برای پرسنل/مدیر مجاز است."

    def has_permission(self, request, view):
        user = request.user
        return bool(user and user.is_authenticated and user.is_personnel)
